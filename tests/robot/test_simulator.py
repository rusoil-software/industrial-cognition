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
# ==============================================================================
"""The simulated controller, exercised over a real TCP socket.

The point of this file is that nothing here is mocked: a socket is opened, MBAP
PDUs go over it, and the answers are parsed by the same client the field uses. If
these tests pass, the simulator is a usable stand-in for hardware on a bench - which
is what makes the containerised deployment meaningful.
"""

from __future__ import annotations

import socket

import pytest

from src.robot.exceptions import ModbusDeviceException
from src.robot.service import ModbusService
from src.robot.simulator import SIMULATOR_MAGIC, SimulatedController, SimulatorServer
from src.robot.transports import TcpTransport


def make_service(server: SimulatorServer) -> ModbusService:
    transport = TcpTransport(host=server.host, port=server.port, timeout=2.0)
    service = ModbusService(transport, retries=0, retry_delay=0.0)
    assert service.connect() is True
    return service


@pytest.fixture()
def server() -> SimulatorServer:
    with SimulatorServer(host="127.0.0.1", port=0) as running:
        yield running


# --------------------------------------------------------------------------- #
# Identity and addressing
# --------------------------------------------------------------------------- #
def test_the_identity_register_carries_the_magic(server: SimulatorServer) -> None:
    """Discovery distinguishes us from a random open port by reading register 0."""
    service = make_service(server)
    try:
        assert service.read_register(0) == SIMULATOR_MAGIC
    finally:
        service.close()


def test_a_read_returns_what_was_written(server: SimulatorServer) -> None:
    service = make_service(server)
    try:
        service.write_registers(40001, (1650, 1200))
        assert service.read_registers(40001, 2) == [1650, 1200]
        service.write_register(40003, 1)
        assert service.read_register(40003) == 1
    finally:
        service.close()


def test_the_controller_records_writes_for_inspection(server: SimulatorServer) -> None:
    service = make_service(server)
    try:
        service.write_registers(40001, (1, 2))
        snapshot = server.controller.snapshot()
        assert snapshot[40001] == 1
        assert snapshot[40002] == 2
        assert len(server.controller.writes) >= 1
    finally:
        service.close()


def test_an_unmapped_address_is_refused_with_an_exception_pdu(
    server: SimulatorServer,
) -> None:
    """A controller that silently accepts anything hides a wrong register map."""
    service = make_service(server)
    try:
        with pytest.raises(ModbusDeviceException) as caught:
            service.read_register(45000)
        assert caught.value.exception_code == 2
    finally:
        service.close()


def test_a_write_outside_the_window_is_refused(server: SimulatorServer) -> None:
    service = make_service(server)
    try:
        with pytest.raises(ModbusDeviceException):
            service.write_register(45000, 1)
    finally:
        service.close()


def test_the_window_bounds_are_configurable() -> None:
    controller = SimulatedController(window=100, extra_addresses=(40001,))
    assert controller.window_ok(0, 1) is True
    assert controller.window_ok(99, 1) is True
    assert controller.window_ok(100, 1) is False
    # A read that straddles the end of the window is refused as a whole, not truncated.
    assert controller.window_ok(99, 2) is False
    assert controller.exists(40001) is True


# --------------------------------------------------------------------------- #
# Transport behaviour
# --------------------------------------------------------------------------- #
def test_a_closed_port_is_reported_as_a_failed_connection() -> None:
    """A refused connection is a COMM_ERROR on the service, not a hang or a traceback."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    transport = TcpTransport(host="127.0.0.1", port=free_port, timeout=0.5)
    service = ModbusService(transport, retries=0, retry_delay=0.0)
    assert service.connect() is False
    assert service.last_error is not None
    assert service.last_error.startswith("COMM_ERROR")


def test_the_server_survives_a_client_that_hangs_up(server: SimulatorServer) -> None:
    """One aborted connection must not take the simulator down for the next client."""
    with socket.create_connection((server.host, server.port), timeout=2.0) as rude:
        rude.sendall(b"\x00")
    service = make_service(server)
    try:
        assert service.read_register(0) == SIMULATOR_MAGIC
    finally:
        service.close()


def test_two_clients_are_served_in_turn(server: SimulatorServer) -> None:
    first = make_service(server)
    second = make_service(server)
    try:
        first.write_register(40002, 7)
        assert second.read_register(40002) == 7
    finally:
        first.close()
        second.close()

