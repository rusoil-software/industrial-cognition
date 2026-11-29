# Copyright (c), The Rusoil Software Development Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# author : Konstantin Ustiuzhanin
# date   : 2026-Nov-28
# ==============================================================================

"""A small Modbus TCP server that speaks real bytes to the real client.

Why this exists rather than a mock of ``ModbusService``: the interesting failures in this
layer are framing failures - a wrong MBAP length, a transaction id that is not echoed, a
byte count that disagrees with the payload, an exception response nobody parses. A test
double at the method level cannot produce any of them. This server accepts a socket
connection, parses the request, and answers with the bytes a controller would send.

It is also what runs in the dev cluster (``k8s/base/deployment-modbus-sim.yaml``), so the
code path exercised by ``scripts/e2e_pipeline.py`` is the same one the client uses in
production - the only difference is the host name it dials.

Supported: FC03/FC04 reads, FC06/FC16 writes, and the exception responses that make a
misconfigured register map visible (``0x02`` for an address outside the window, ``0x01``
for an unsupported function, ``0x03`` for an impossible value).

Usage::

    python -m src.robot.simulator --port 5020 --verbose
"""

from __future__ import annotations

import argparse
import logging
import os
import socketserver
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "SIMULATOR_MAGIC",
    "SimulatedController",
    "SimulatorServer",
    "main",
]

logger = logging.getLogger("robot.simulator")

#: Written to register 0 by :class:`SimulatedController`. Discovery reads it to tell a
#: simulator from a controller that merely has port 502 open; a real PLC answers with its
#: own register 0 value (or an exception), which is exactly the distinction wanted.
SIMULATOR_MAGIC = 0x534D  # "SM"

#: Function codes the server implements. Anything else gets exception 0x01.
READ_HOLDING_REGISTERS = 0x03
READ_INPUT_REGISTERS = 0x04
WRITE_SINGLE_REGISTER = 0x06
WRITE_MULTIPLE_REGISTERS = 0x10

ILLEGAL_FUNCTION = 0x01
ILLEGAL_DATA_ADDRESS = 0x02
ILLEGAL_DATA_VALUE = 0x03

EXCEPTION_FLAG = 0x80


@dataclass
class SimulatedController:
    """The register file, and the rules about which addresses exist.

    A window rather than a sparse dict: an address outside it must answer exception 0x02,
    because that is what a controller does for an unmapped register and it is the failure
    a wrong ``RobotMapping`` produces on day one.
    """

    window: int = 40200
    #: Addresses above ``window`` that exist anyway. The ``RobotMapping`` defaults write
    #: to 40001/40003, and a 4xxxx reference is a *document* convention, not an address
    #: every controller agrees on - so the simulator accepts both readings and lets the
    #: mapping decision be confirmed against hardware later.
    #:
    #: The window starts at 40200 rather than 10000 because the publication block lives
    #: at 40100-40199 (`doc/modbus-block.md` §2): a 10000-register window answers every
    #: block write with exception 0x02, which looks exactly like a wrong register map on
    #: a real controller and wasted an afternoon once.
    extra_addresses: tuple[int, ...] = (40001, 40002, 40003)
    registers: dict[int, int] = field(default_factory=dict)
    writes: list[tuple[float, int, tuple[int, ...]]] = field(default_factory=list)
    reads: list[tuple[float, int, int]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if not self.registers:
            self.registers[0] = SIMULATOR_MAGIC

    # -- validation --------------------------------------------------------
    def exists(self, address: int) -> bool:
        return 0 <= address < self.window or address in self.extra_addresses

    def window_ok(self, start: int, count: int) -> bool:
        if count <= 0:
            return False
        return all(self.exists(start + offset) for offset in range(count))

    # -- operations --------------------------------------------------------
    def read(self, start: int, count: int, *, input_registers: bool = False) -> list[int]:
        with self._lock:
            self.reads.append((time.time(), start, count))
            if not self.window_ok(start, count):
                raise _ModbusServerError(ILLEGAL_DATA_ADDRESS)
            return [self.registers.get(start + offset, 0) for offset in range(count)]

    def write(self, start: int, values: tuple[int, ...]) -> None:
        with self._lock:
            if not self.window_ok(start, len(values)):
                raise _ModbusServerError(ILLEGAL_DATA_ADDRESS)
            for offset, value in enumerate(values):
                if not 0 <= value <= 0xFFFF:
                    raise _ModbusServerError(ILLEGAL_DATA_VALUE)
            for offset, value in enumerate(values):
                self.registers[start + offset] = value
            self.writes.append((time.time(), start, tuple(values)))

    def snapshot(self) -> dict[int, int]:
        with self._lock:
            return dict(self.registers)

    def last_write(self) -> Optional[tuple[int, tuple[int, ...]]]:
        with self._lock:
            if not self.writes:
                return None
            _, start, values = self.writes[-1]
            return start, values


class _ModbusServerError(Exception):
    """A Modbus exception response, raised internally and turned into bytes."""

    def __init__(self, code: int) -> None:
        super().__init__(f"modbus exception 0x{code:02X}")
        self.code = code


class _Handler(socketserver.BaseRequestHandler):
    """One connection: read one MBAP frame, answer it, repeat until the peer leaves."""

    def handle(self) -> None:  # noqa: D401 - socketserver API
        self.request.settimeout(30.0)
        while True:
            header = self._read_exactly(7)
            if header is None:
                return
            transaction_id, protocol_id, length, unit_id = struct.unpack(">HHHB", header)
            if protocol_id != 0:
                # Not Modbus at all; the only sane answer is to drop the connection,
                # because there is no unit to address an exception to.
                logger.warning("dropping a request with protocol id %s", protocol_id)
                return
            if length < 2 or length > 260:
                logger.warning("dropping a request with impossible length %s", length)
                return
            pdu = self._read_exactly(length - 1)
            if pdu is None:
                return
            response = self.server.respond(unit_id, pdu)  # type: ignore[attr-defined]
            self.request.sendall(
                struct.pack(">HHHB", transaction_id, 0, len(response) + 1, unit_id) + response
            )

    def _read_exactly(self, count: int) -> Optional[bytes]:
        buffer = b""
        while len(buffer) < count:
            try:
                chunk = self.request.recv(count - len(buffer))
            except (TimeoutError, OSError):
                return None
            if not chunk:
                return None
            buffer += chunk
        return buffer


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address: tuple[str, int], controller: SimulatedController, verbose: bool):
        super().__init__(address, _Handler)
        self.controller = controller
        self.verbose = verbose

    def respond(self, unit_id: int, pdu: bytes) -> bytes:
        """Turn one request PDU into one response PDU."""
        function = pdu[0]
        try:
            if function in (READ_HOLDING_REGISTERS, READ_INPUT_REGISTERS):
                start, count = struct.unpack(">HH", pdu[1:5])
                if count < 1 or count > 125:
                    raise _ModbusServerError(ILLEGAL_DATA_VALUE)
                values = self.controller.read(
                    start, count, input_registers=function == READ_INPUT_REGISTERS
                )
                body = struct.pack(">BB", function, len(values) * 2) + struct.pack(
                    f">{len(values)}H", *values
                )
            elif function == WRITE_SINGLE_REGISTER:
                address, value = struct.unpack(">HH", pdu[1:5])
                self.controller.write(address, (value,))
                body = pdu[:5]
            elif function == WRITE_MULTIPLE_REGISTERS:
                start, count = struct.unpack(">HH", pdu[1:5])
                if count < 1 or count > 123:
                    raise _ModbusServerError(ILLEGAL_DATA_VALUE)
                expected = 5 + count * 2 + 1  # + byte-count byte
                if len(pdu) < expected:
                    raise _ModbusServerError(ILLEGAL_DATA_VALUE)
                byte_count = pdu[5]
                if byte_count != count * 2:
                    raise _ModbusServerError(ILLEGAL_DATA_VALUE)
                values = struct.unpack(f">{count}H", pdu[6 : 6 + byte_count])
                self.controller.write(start, tuple(values))
                body = pdu[:5]
            else:
                raise _ModbusServerError(ILLEGAL_FUNCTION)
        except _ModbusServerError as error:
            if self.verbose:
                logger.info("unit %s fc 0x%02X -> exception 0x%02X", unit_id, function, error.code)
            return struct.pack(">BB", function | EXCEPTION_FLAG, error.code)

        if self.verbose:
            logger.info("unit %s fc 0x%02X -> %s bytes", unit_id, function, len(body))
        return body


class SimulatorServer:
    """The server as a context manager, for tests and for ``python -m``.

    ``port=0`` binds an ephemeral port, which is what tests want; ``address`` reports what
    was actually bound, so a test never hardcodes 502.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 502,
        controller: Optional[SimulatedController] = None,
        *,
        verbose: bool = False,
    ) -> None:
        self.controller = controller or SimulatedController()
        self._server = _Server((host, port), self.controller, verbose)
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def host(self) -> str:
        return str(self._server.server_address[0])

    def start(self) -> "SimulatorServer":
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="modbus-simulator",
            daemon=True,
        )
        self._thread.start()
        logger.info("modbus simulator listening on %s:%s", self.host, self.port)
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> "SimulatorServer":
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


def _int_from_environment(name: str, fallback: int) -> int:
    """Read an integer, ignoring values that are not one.

    Kubernetes injects docker-link style variables for every Service in the namespace, so a
    Service named `modbus-sim` overwrites `MODBUS_SIM_PORT` with `tcp://10.96.0.12:502` before
    our own `env:` entry can be honoured (the injected value wins when the pod spec does not
    set it). Rather than crash on a startup that is otherwise perfectly valid, ignore anything
    that is not a plain integer and keep the declared default.
    """
    raw = os.getenv(name)
    if raw is None:
        return fallback
    text = raw.strip()
    try:
        return int(text)
    except ValueError:
        logger.warning("%s=%r is not an integer; using %s", name, raw, fallback)
        return fallback


def _config_from_environment() -> tuple[int, bool]:
    port = _int_from_environment("MODBUS_SIM_PORT", 502)
    verbose = os.getenv("MODBUS_SIM_VERBOSE", "").strip().lower() in ("1", "true", "yes")
    return port, verbose


def main(argv: Optional[list[str]] = None) -> int:
    """Run the simulator until interrupted."""
    default_port, default_verbose = _config_from_environment()
    parser = argparse.ArgumentParser(description="Modbus TCP simulator")
    parser.add_argument("--host", default=os.getenv("MODBUS_SIM_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--window", type=int, default=_int_from_environment("MODBUS_SIM_WINDOW", 10000))
    parser.add_argument("--verbose", action="store_true", default=default_verbose)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    controller = SimulatedController(window=args.window)
    server = SimulatorServer(args.host, args.port, controller, verbose=args.verbose).start()
    logger.warning(
        "modbus simulator on port %s - a simulator, not a controller; no robot will move",
        server.port,
    )
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        logger.info("simulator stopping")
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
