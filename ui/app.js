/*
 * Copyright (c), The Rusoil Software Development Team. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Operator console - Vue 3, no build step.
 *
 * Why no bundler: the whole application is one view over three endpoints
 * (/cameras, /ws/detections, /cameras/{id}/prompt). A Vite project would add a Node
 * toolchain to the image and a build step to CI for no user-visible benefit yet. The
 * component is written so it can be lifted into a single-file component unchanged if
 * that changes - it has no globals beyond `Vue`.
 *
 * Overlay note: the MJPEG preview and the detection stream are independent. The image
 * is "what the camera sees now" (a few frames per second) and the boxes are "what the
 * last analysed frame contained". They are aligned by frame number in the status bar
 * rather than pretended to be frame-synchronised, because the inference latency is
 * seconds on CPU and pretending otherwise would make the overlay look broken.
 */
const { createApp, ref, computed, onMounted, onBeforeUnmount, nextTick } = Vue;


createApp({
  setup() {
    const cameras = ref([]);
    const cameraId = ref("main");
    const newCameraId = ref("");
    const showRegistry = ref(false);
    const scanning = ref(false);
    const scanned = ref(false);
    const discovery = ref({ devices: [], network: [], hint: "" });
    const register = ref({ id: "", label: "", source: "", username: "", password: "", activate: true });
    const registering = ref(false);
    const registryHint = ref("");
    const queries = ref([{ label: "metal sheet", threshold: 0.25 }]);
    const applied = ref([]);
    const detections = ref([]);
    const history = ref([]);
    // Which overlay is open: null, "task", "robot" or "results". Setup that an
    // operator touches once (the task editor, the controller address, the camera
    // geometry) lives behind one of these so the dashboard stays one screen; the
    // read-only state it configures stays on the panel.
    const modal = ref(null);
    const timings = ref(null);
    const lastFrameNumber = ref("-");
    const wsConnected = ref(false);
    const pipelineRunning = ref(false);
    const streaming = ref(false);
    const streamError = ref("");
    const streamNonce = ref(0);
    const tracks = ref([]);
    const tracking = ref({ enabled: false, tracker: null, reason: null, tracks: 0 });
    // Latest station answer: {present, reason, detection, offered, accepted} or null.
    const presence = ref(null);
    const frameAge = ref(null);
    const liveState = ref("unknown");
    const deleting = ref("");
    const saving = ref(false);
    const message = ref("");
    const messageKind = ref("ok");
    const resultFps = ref(0);
    const authenticated = ref(false);
    // Who is looking, and which page they are on. `identity` mirrors
    // /auth/status; `view` is 'dashboard' or 'admin'. The station has no
    // account: it is authenticated as itself and always sees the board.
    const identity = ref({});
    const status = ref(null);
    const view = ref("dashboard");
    const busy = ref(false);
    const loginForm = ref({ username: "", password: "" });
    const bootstrapForm = ref({ username: "", password: "" });
    const operatorNames = ref([]);
    const loginHint = ref("");
    // Administration page data, filled by /admin/overview.
    const links = ref([]);
    const operators = ref([]);
    const sessions = ref([]);
    const tokens = ref([]);
    const operatorForm = ref({ username: "", password: "", display_name: "", role: "operator" });
    const myTokens = ref([]);
    const tokenForm = ref({ label: "", expires_in_days: null });
    const passwordForm = ref({ current_password: "", new_password: "", confirm: "" });
    const newSecret = ref("");
    const viewport = ref(null);
    const overlay = ref(null);
    // The Modbus leg: null until /status answers, so the panel can tell "no robot
    // configured" (enabled: false) from "not loaded yet".
    const robot = ref(null);
    const robotDevices = ref([]);
    const robotHint = ref("");
    const robotBusy = ref(false);
    const robotMessage = ref("");
    const robotMessageKind = ref("ok");
    // Manual target entry: discovery only sweeps the hosts this deployment knows,
    // so a controller on another subnet is typed in.
    const targetForm = ref({ host: "", port: 502 });
    // The camera geometry: what the projection uses to turn pixels into millimetres.
    // `geometryForm` is the editable copy, `geometryDirty` stops the poll from
    // overwriting a number the operator is in the middle of typing.
    const cameraGeometry = ref(null);
    const geometryForm = ref({ height_mm: 2500, fov_degrees: 60 });
    const geometryBusy = ref(false);
    const geometryDirty = ref(false);

    let socket = null;
    let redrawQueued = false;
    let healthTimer = null;
    let retryTimer = null;
    let resultTimes = [];
    const seenLabels = new Map();
    const palette = ["#4ade80", "#60a5fa", "#fbbf24", "#f472b6", "#a78bfa", "#22d3ee"];

    const streamUrl = computed(
      () =>
        `/cameras/${encodeURIComponent(cameraId.value)}/stream` +
        `?ts=${streamNonce.value}`
    );

    // "Skipped" is the sum of the quiet gates: disabled, unarmed, duplicate, throttled and
    // backing off. A number that keeps climbing while the link is armed is the bridge
    // deciding not to write, which is exactly what an operator needs to see.
    const robotSkipped = computed(() => {
      const counters = (robot.value && robot.value.counters) || null;
      if (!counters) return 0;
      return (
        (counters.skipped_disabled || 0) +
        (counters.skipped_unarmed || 0) +
        (counters.skipped_duplicate || 0) +
        (counters.skipped_backoff || 0)
      );
    });

    function colourFor(label) {
      if (!seenLabels.has(label)) {
        seenLabels.set(label, palette[seenLabels.size % palette.length]);
      }
      return seenLabels.get(label);
    }

    async function api(path, options) {
      const response = await fetch(path, {
        headers: { "content-type": "application/json" },
        ...options,
      });
      const text = await response.text();
      let body = null;
      try {
        body = text ? JSON.parse(text) : null;
      } catch (error) {
        body = { detail: text };
        if (/^\s*</.test(text)) {
          // The console nginx forwards a fixed list of API prefixes; anything else
          // lands on `location /` and returns this page, so a POST looks successful
          // and creates nothing. Name the real fault instead of echoing HTML.
          body = {
            detail: `${path} is not proxied by the console (ui/nginx.conf) - the request got the page back instead of the API`,
          };
        }
      }
      if (response.status === 401) {
        authenticated.value = false;
        throw new Error("authentication required");
      }
      if (!response.ok) {
        const detail = body && body.detail ? body.detail : response.statusText;
        if (Array.isArray(detail)) {
          // FastAPI validation errors arrive as [{loc, msg, ...}] - a wall of JSON
          // is not a message an operator can act on.
          const lines = detail.map((item) => {
            const where = Array.isArray(item.loc)
              ? item.loc.filter((part) => part !== "body").join(".")
              : "";
            return where ? `${where}: ${item.msg}` : String(item.msg || item);
          });
          throw new Error(lines.join("; "));
        }
        throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      }
      return body;
    }

    function flash(text, kind) {
      message.value = text;
      messageKind.value = kind || "ok";
      window.setTimeout(() => {
        if (message.value === text) message.value = "";
      }, 6000);
    }

    async function refreshCameras() {
      try {
        const body = await api("/cameras");
        cameras.value = body.cameras || [];
        const current = cameras.value.find((camera) => camera.camera_id === cameraId.value);
        if (!current && cameras.value.length) {
          cameraId.value = cameras.value[0].camera_id;
        }
        pipelineRunning.value = cameras.value.some((camera) => camera.running);
      } catch (error) {
        pipelineRunning.value = false;
      }
    }

    function addCamera() {
      const id = newCameraId.value.trim();
      if (!id) return;
      cameraId.value = id;
      newCameraId.value = "";
      refreshCameras();
      loadPrompts();
    }

    function toggleRegistry() {
      showRegistry.value = !showRegistry.value;
      // Scanning opens every local device and waits for ONVIF answers (seconds), so it
      // runs when the operator asks for it - never on page load.
      if (!showRegistry.value) registryHint.value = "";
    }

    async function scanCameras() {
      scanning.value = true;
      registryHint.value = "";
      try {
        const body = await api("/cameras/discover?include_network=true&timeout=2.0");
        discovery.value = {
          devices: body.devices || [],
          network: body.network || [],
          hint: body.hint || "",
        };
        scanned.value = true;
        if (!body.credentials_configured) {
          registryHint.value =
            "CAMERA_CRED_KEY is not configured on the server: cameras that need a password " +
            "cannot be registered until it is set (doc/camera.md).";
        }
      } catch (error) {
        flash(String(error.message || error), "error");
      } finally {
        scanning.value = false;
      }
    }

    function slugifySource(text) {
      const slug = String(text || "")
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-+|-+$/g, "")
        .slice(0, 48);
      return slug || "camera";
    }

    function useSource(source, label) {
      register.value.source = String(source);
      if (!register.value.id.trim()) {
        register.value.id = slugifySource(register.value.source);
      }
      if (label && !register.value.label.trim()) {
        register.value.label = label;
      }
    }

    async function registerCamera() {
      registering.value = true;
      try {
        const body = await api("/cameras", {
          method: "POST",
          body: JSON.stringify({
            id: register.value.id.trim(),
            label: register.value.label.trim() || register.value.id.trim(),
            source: register.value.source.trim(),
            username: register.value.username.trim() || null,
            password: register.value.password || null,
            activate: register.value.activate,
          }),
        });
        flash(`camera ${body.camera_id} registered`, "ok");
        register.value = { id: "", label: "", source: "", username: "", password: "", activate: true };
        cameraId.value = body.camera_id;
        await refreshCameras();
        onCameraChange();
      } catch (error) {
        flash(String(error.message || error), "error");
      } finally {
        registering.value = false;
      }
    }

    async function activateCamera(id) {
      try {
        await api(`/cameras/${encodeURIComponent(id)}/activate`, { method: "POST" });
        flash(`capture follows ${id}`, "ok");
        cameraId.value = id;
        await refreshCameras();
        streaming.value = false;
        nextTick(startStream);
      } catch (error) {
        flash(String(error.message || error), "error");
      }
    }

    async function probeCamera(id) {
      try {
        const body = await api(`/cameras/${encodeURIComponent(id)}/probe`, { method: "POST" });
        registryHint.value = body.ok
          ? `${id}: ${body.width}×${body.height} in ${Math.round(body.latency_ms)} ms`
          : `${id}: ${body.detail}`;
      } catch (error) {
        flash(String(error.message || error), "error");
      }
    }

    async function deleteCamera(id) {
      if (!window.confirm(`Remove camera ${id} and its detection task?`)) return;
      deleting.value = id;
      try {
        await api(`/cameras/${encodeURIComponent(id)}`, { method: "DELETE" });
        flash(`camera ${id} removed`, "ok");
        tracks.value = [];
        // Drop the row locally as well: a refresh that races the delete, or a list built
        // from a leftover prompt, must not leave the entry on screen.
        cameras.value = cameras.value.filter((entry) => entry.camera_id !== id);
        const wasSelected = cameraId.value === id;
        if (wasSelected) {
          // The registry stops capture when the active camera is deleted, so the console
          // must not keep showing the removed camera's stream.
          cameraId.value = "";
          streaming.value = false;
          detections.value = [];
        }
        await refreshCameras();
        if (wasSelected) onCameraChange();
      } catch (error) {
        flash(String(error.message || error), "error");
      } finally {
        deleting.value = "";
      }
    }

    // Polling /status is what makes the console honest about the connection: the MJPEG
    // stream keeps the last frame on screen when capture dies, so only the age of the
    // newest frame tells an operator whether the camera is still there.
    async function pollHealth() {
      try {
        const body = await api("/status");
        const latest = body.latest_frame || null;
        // "Late" is relative to the cadence capture was asked for: a dev replay at 0.2 FPS
        // is healthy at four seconds of age, a 30 FPS camera at four seconds is dead.
        const staleAfter = (latest && latest.stale_after_seconds) || 5;
        frameAge.value = latest ? latest.age_seconds : null;
        const running = Boolean(body.running);
        const capturedCamera = (body.pipeline && body.pipeline.camera_id) || null;
        if (!running || !latest) {
          liveState.value = running ? "waiting" : "offline";
        } else if (capturedCamera && capturedCamera !== cameraId.value) {
          liveState.value = "other";
        } else {
          liveState.value = latest.age_seconds <= staleAfter ? "live" : "stale";
        }
        tracking.value = body.tracking || tracking.value;
        if (!tracking.value.enabled) tracks.value = [];
        // The robot panel reads from the same poll: the link state, the counters and the
        // last command are all properties of the service process, not of this page.
        robot.value = body.robot || null;
        // Seed the manual-entry fields with whatever the bridge is actually pointed
        // at, but never overwrite a half-typed address.
        if (robot.value && !targetForm.value.host) {
          targetForm.value = {
            host: robot.value.target.host || "",
            port: robot.value.target.port || 502,
          };
        }
      } catch (error) {
        liveState.value = "offline";
        frameAge.value = null;
      }
    }

    // -- the Modbus leg ----------------------------------------------------
    // Arming is a deliberate, visible act: the button says "arm", the pill says
    // "armed", and a restart disarms. Nothing here decides safety by itself - the
    // bridge applies the confidence window, the workspace bounds and the staleness
    // rule to every frame regardless of what this panel shows.
    function robotFlash(text, kind) {
      robotMessage.value = text;
      robotMessageKind.value = kind || "ok";
      window.setTimeout(() => {
        if (robotMessage.value === text) robotMessage.value = "";
      }, 6000);
    }

    async function refreshRobot() {
      try {
        robot.value = await api("/robot");
      } catch (error) {
        robot.value = null;
        return;
      }
      // Seed the geometry form once, and again whenever the stored value changes:
      // the input must show what the server holds, not what was typed last.
      const stored = robot.value && robot.value.block ? robot.value.block.geometry : null;
      if (stored && !geometryBusy.value && !geometryDirty.value) {
        geometryForm.height_mm = Math.round(stored.height_mm);
        geometryForm.fov_degrees = stored.fov_degrees;
      }
    }

    async function loadGeometry() {
      try {
        cameraGeometry.value = await api("/settings/camera");
        if (!geometryDirty.value) {
          geometryForm.height_mm = Math.round(cameraGeometry.value.height_mm);
          geometryForm.fov_degrees = cameraGeometry.value.fov_degrees;
        }
      } catch (error) {
        cameraGeometry.value = null;
      }
    }

    async function saveGeometry() {
      geometryBusy.value = true;
      try {
        const body = await api("/settings/camera", {
          method: "PUT",
          body: JSON.stringify({
            height_mm: Number(geometryForm.height_mm),
            fov_degrees: Number(geometryForm.fov_degrees),
          }),
        });
        cameraGeometry.value = body;
        geometryDirty.value = false;
        robotFlash(
          "geometry saved: floor " +
            body.floor_width_mm.toFixed(0) +
            " x " +
            body.floor_height_mm.toFixed(0) +
            " mm"
        );
        await refreshRobot();
      } catch (error) {
        // The endpoint answers 422 with the reason; show it verbatim.
        robotFlash(error.message, "error");
      } finally {
        geometryBusy.value = false;
      }
    }

    async function toggleArm() {
      if (!robot.value) return;
      robotBusy.value = true;
      try {
        const body = await api("/robot/arm", {
          method: "POST",
          body: JSON.stringify({ armed: !robot.value.armed }),
        });
        robot.value = body;
        robotFlash(body.armed ? "armed: detections will be written to the controller" : "disarmed");
      } catch (error) {
        robotFlash(error.message, "error");
      } finally {
        robotBusy.value = false;
      }
    }

    async function toggleStream() {
      if (!robot.value) return;
      robotBusy.value = true;
      try {
        const body = await api("/robot/stream", {
          method: "POST",
          body: JSON.stringify({ enabled: !robot.value.streaming }),
        });
        robot.value = body;
        robotFlash(
          body.streaming
            ? "streaming: every tracked frame is being published"
            : "stream paused: the controller is still connected"
        );
      } catch (error) {
        robotFlash(error.message, "error");
      } finally {
        robotBusy.value = false;
      }
    }

    async function connectRobot() {
      const host = (targetForm.value.host || "").trim();
      if (!host) {
        robotFlash("enter the controller's address first", "error");
        return;
      }
      robotBusy.value = true;
      try {
        robot.value = await api("/robot/target", {
          method: "POST",
          body: JSON.stringify({
            host,
            port: targetForm.value.port || 502,
            unit_id: 1,
          }),
        });
        robotFlash(`target ${host}:${targetForm.value.port || 502}`);
      } catch (error) {
        // 503 carries the reason the controller did not answer; show it verbatim
        // rather than a generic failure, because the address is the operand.
        robotFlash(error.message, "error");
        await refreshRobot();
      } finally {
        robotBusy.value = false;
      }
    }

    async function discoverRobot() {
      robotBusy.value = true;
      try {
        const body = await api("/robot/discover", {
          method: "POST",
          body: JSON.stringify({ hosts: [], port: null, timeout: 0.5 }),
        });
        robotDevices.value = body.reachable || [];
        robotHint.value = body.hint || "";
        if (!robotDevices.value.length) robotFlash("nothing answered on 502", "error");
      } catch (error) {
        robotFlash(error.message, "error");
      } finally {
        robotBusy.value = false;
      }
    }

    async function selectRobot(device) {
      robotBusy.value = true;
      try {
        robot.value = await api("/robot/target", {
          method: "POST",
          body: JSON.stringify({
            host: device.host,
            port: device.port,
            unit_id: device.unit_id || 1,
          }),
        });
        robotFlash(`target ${device.host}:${device.port} (${device.kind})`);
        targetForm.value = { host: device.host, port: device.port };
      } catch (error) {
        robotFlash(error.message, "error");
        await refreshRobot();
      } finally {
        robotBusy.value = false;
      }
    }

    async function testRobot() {
      robotBusy.value = true;
      try {
        const body = await api("/robot/test", {
          method: "POST",
          body: JSON.stringify({ x_norm: 0.5, y_norm: 0.5 }),
        });
        const xy = body.readback && body.readback.xy ? body.readback.xy.join(", ") : "-";
        robotFlash(
          body.verified ? `verified: registers now ${xy}` : `written but not verified (${xy})`,
          body.verified ? "ok" : "error"
        );
      } catch (error) {
        robotFlash(error.message, "error");
      } finally {
        robotBusy.value = false;
        refreshRobot();
      }
    }

    function retryStream() {

      // A closed MJPEG response leaves the <img> on its last frame; bumping the nonce
      // opens a new stream so a restarted capture comes back without a page reload.
      streamNonce.value += 1;
      streaming.value = true;
    }

    function onCameraChange() {
      streamError.value = "";
      streaming.value = false;
      detections.value = [];
      applied.value = [];
      history.value = [];
      loadPrompts();
      nextTick(startStream);
    }

    async function loadPrompts() {
      try {
        const body = await api(`/cameras/${encodeURIComponent(cameraId.value)}/prompt`);
        applied.value = body.prompts || [];
        queries.value = (body.prompts || []).map((query) => ({
          label: query.label,
          threshold: query.threshold,
        }));
        if (!queries.value.length) queries.value = [{ label: "", threshold: 0.25 }];
      } catch (error) {
        applied.value = [];
        if (!/404|no detection prompt/.test(String(error.message))) {
          flash(error.message, "error");
        }
      }
    }

    async function savePrompts() {
      saving.value = true;
      try {
        const body = await api(`/cameras/${encodeURIComponent(cameraId.value)}/prompt`, {
          method: "PUT",
          body: JSON.stringify({
            prompts: queries.value
              .filter((query) => query.label && query.label.trim())
              .map((query) => ({ label: query.label.trim(), threshold: query.threshold })),
          }),
        });
        applied.value = body.prompts || [];
        flash("task applied - the next frames use it");
      } catch (error) {
        flash(error.message, "error");
      } finally {
        saving.value = false;
      }
    }

    async function clearPrompts() {
      try {
        await api(`/cameras/${encodeURIComponent(cameraId.value)}/prompt`, { method: "DELETE" });
        applied.value = [];
        queries.value = [{ label: "", threshold: 0.25 }];
        flash("task cleared");
      } catch (error) {
        flash(error.message, "error");
      }
    }

    function addQuery() {
      queries.value.push({ label: "", threshold: 0.25 });
    }

    function openModal(name) {
      modal.value = name;
      if (name === "account") loadMyTokens();
    }

    function closeModal() {
      modal.value = null;
    }

    // Escape closes whatever is open. Bound once in onMounted and removed again on
    // unmount, because the console is opened and closed by operators all shift.
    function onKeydown(event) {
      if (event.key === "Escape" && modal.value) {
        closeModal();
      }
    }

    function startStream() {
      streamError.value = "";
      streaming.value = true;
      streamNonce.value += 1;
    }

    function onFeedLoad() {
      streamError.value = "";
      resizeOverlay();
      // Every MJPEG part fires `load`: redraw the overlay here so tracked boxes land on
      // the frame that is actually on screen, not on the previous one.
      scheduleDraw();
    }

    function onFeedError() {
      streamError.value = "no live frames - waiting for the camera";
      streaming.value = false;
      liveState.value = "offline";
      if (retryTimer) window.clearTimeout(retryTimer);
      retryTimer = window.setTimeout(() => {
        if (authenticated.value) retryStream();
      }, 5000);
    }

    function resizeOverlay() {
      const canvas = overlay.value;
      const image = canvas && canvas.parentElement.querySelector(".feed");
      if (!canvas || !image || !image.clientWidth) return;
      const ratio = window.devicePixelRatio || 1;
      canvas.width = image.clientWidth * ratio;
      canvas.height = image.clientHeight * ratio;
      canvas.style.width = `${image.clientWidth}px`;
      canvas.style.height = `${image.clientHeight}px`;
      draw();
    }

    function draw() {
      const canvas = overlay.value;
      if (!canvas) return;
      const context = canvas.getContext("2d");
      const ratio = window.devicePixelRatio || 1;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      const width = canvas.width / ratio;
      const height = canvas.height / ratio;
      context.clearRect(0, 0, width, height);

      function box(item) {
        return {
          x: item.x_norm * width,
          y: item.y_norm * height,
          w: item.width_norm * width,
          h: item.height_norm * height,
        };
      }

      function label(text, left, top, colour) {
        context.font = "600 12px system-ui, sans-serif";
        const padding = 4;
        const textWidth = context.measureText(text).width;
        const labelY = top > 18 ? top - 18 : top + 2;
        context.fillStyle = colour;
        context.fillRect(left, labelY, textWidth + padding * 2, 16);
        context.fillStyle = "#0b1120";
        context.fillText(text, left + padding, labelY + 12);
      }

      // Without trackers the last inference is all we have: draw it solid, with its
      // confidence, and say nothing about where the object is now. With trackers the
      // inference boxes would be a second, older opinion painted over the live video -
      // they lag by a whole inference, so they contradict the picture instead of
      // explaining it. Only tracks are drawn then.
      if (!tracks.value.length) {
        for (const detection of detections.value) {
          const { x, y, w, h } = box(detection);
          const colour = colourFor(detection.object_type);
          context.lineWidth = 2;
          context.strokeStyle = colour;
          context.strokeRect(x, y, w, h);
          label(
            `${detection.object_type} ${(detection.confidence * 100).toFixed(0)}%`,
            x,
            y,
            colour
          );
        }
      }

      // Tracked boxes move with the video between inferences; they are the primary
      // signal, so they are solid and sit on top.
      for (const track of tracks.value) {
        const { x, y, w, h } = box(track);
        const colour = colourFor(track.object_type);
        context.save();
        if (track.stale) context.setLineDash([6, 4]);
        context.lineWidth = track.stale ? 2 : 3;
        context.strokeStyle = colour;
        context.strokeRect(x, y, w, h);
        context.restore();
        label(`${track.object_type} #${track.track_id}`, x, y, colour);
      }
    }

    function scheduleDraw() {
      if (redrawQueued) return;
      redrawQueued = true;
      window.requestAnimationFrame(() => {
        redrawQueued = false;
        draw();
      });
    }

    function summarise(items) {
      if (!items.length) return "nothing";
      const counts = {};
      for (const item of items) {
        counts[item.object_type] = (counts[item.object_type] || 0) + 1;
      }
      return Object.entries(counts)
        .map(([label, count]) => `${label}×${count}`)
        .join(", ");
    }

    // A wall clock is the wrong thing to show for a session table: an administrator
    // needs "how long ago", and a stale tab should not look like a live one.
    function shortTime(value) {
      if (!value) return "";
      const when = new Date(value);
      if (Number.isNaN(when.getTime())) return value;
      const seconds = Math.max(0, Math.round((Date.now() - when.getTime()) / 1000));
      if (seconds < 60) return `${seconds}s ago`;
      if (seconds < 3600) return `${Math.round(seconds / 60)}m ago`;
      if (seconds < 86400) return `${Math.round(seconds / 3600)}h ago`;
      return `${Math.round(seconds / 86400)}d ago`;
    }

    async function signInAccount() {
      busy.value = true;
      try {
        const body = await api("/auth/login", {
          method: "POST",
          body: JSON.stringify({
            username: loginForm.value.username.trim(),
            password: loginForm.value.password,
          }),
        });
        loginForm.value.password = "";
        identity.value = { ...(identity.value || {}), username: body.username, role: body.role };
        await enterConsole();
      } catch (error) {
        flash(error.message || "could not sign in", "error");
      } finally {
        busy.value = false;
      }
    }

    async function searchOperators(event) {
      const query = (event && event.target ? event.target.value : loginForm.value.username) || "";
      try {
        const body = await api(`/auth/operators?q=${encodeURIComponent(query.trim())}`);
        operatorNames.value = body.operators || [];
        loginHint.value = operatorNames.value.length ? "" : "no account matches that name";
      } catch (error) {
        operatorNames.value = [];
      }
    }

    async function bootstrapAdmin() {
      busy.value = true;
      try {
        await api("/admin/bootstrap", {
          method: "POST",
          body: JSON.stringify({
            username: bootstrapForm.value.username.trim(),
            password: bootstrapForm.value.password,
          }),
        });
        flash("administrator created — sign in with it", "ok");
        bootstrapForm.value = { username: "", password: "" };
        await loadStatus();
      } catch (error) {
        flash(error.message || "could not create the administrator", "error");
      } finally {
        busy.value = false;
      }
    }

    async function loadStatus() {
      try {
        const body = await api("/auth/status");
        status.value = body;
        identity.value = body;
        authenticated.value = Boolean(body.authenticated);
        //: Admins land on the administration page, everyone else on the board.
        //: The station has no account at all: it watches and nothing more.
        view.value = body.may_administer ? "admin" : "dashboard";
        if (view.value === "admin") await loadAdmin();
        return body;
      } catch (error) {
        authenticated.value = false;
        status.value = null;
        throw error;
      }
    }

    async function enterConsole() {
      const body = await loadStatus();
      if (!body.authenticated) return;
      if (view.value === "dashboard") {
        await refreshCameras();
        await loadPrompts();
        startStream();
        connect();
      }
    }

    async function signOut() {
      busy.value = true;
      try {
        await api("/auth/login", { method: "DELETE" });
      } catch (error) {
        // A failed sign-out still drops the local view.
      } finally {
        busy.value = false;
      }
      authenticated.value = false;
      view.value = "dashboard";
      if (socket) socket.close();
      socket = null;
      streaming.value = false;
      await loadStatus().catch(() => {});
    }

    // --- administration ----------------------------------------------------
    async function loadAdmin() {
      try {
        const body = await api("/admin/overview");
        links.value = body.links || [];
        operators.value = body.operators || [];
        sessions.value = body.sessions || [];
        tokens.value = body.tokens || [];
      } catch (error) {
        flash(error.message || "could not load the accounts", "error");
      }
    }

    async function createOperator() {
      busy.value = true;
      try {
        await api("/admin/operators", {
          method: "POST",
          body: JSON.stringify({
            username: operatorForm.value.username.trim(),
            password: operatorForm.value.password,
            display_name: operatorForm.value.display_name.trim(),
            role: operatorForm.value.role,
          }),
        });
        flash(`login for ${operatorForm.value.username.trim()} created`, "ok");
        operatorForm.value = { username: "", password: "", display_name: "", role: "operator" };
        closeModal();
        await loadAdmin();
      } catch (error) {
        flash(error.message || "could not create the login", "error");
      } finally {
        busy.value = false;
      }
    }

    async function revokeOperator(person) {
      if (!window.confirm(`Revoke ${person.username} and close every session it opened?`)) return;
      try {
        await api(`/admin/operators/${person.id}`, { method: "DELETE" });
        flash(`${person.username} revoked`, "ok");
        await loadAdmin();
      } catch (error) {
        flash(error.message || "could not revoke", "error");
      }
    }

    async function revokeSession(session) {
      try {
        await api(`/admin/sessions/${session.id}`, { method: "DELETE" });
        flash(`session of ${session.username} closed`, "ok");
        await loadAdmin();
      } catch (error) {
        flash(error.message || "could not close the session", "error");
      }
    }

    async function revokeAnyToken(token) {
      try {
        await api(`/admin/tokens/${token.id}`, { method: "DELETE" });
        flash(`token ${token.label} revoked`, "ok");
        await loadAdmin();
      } catch (error) {
        flash(error.message || "could not revoke the token", "error");
      }
    }

    // --- my API tokens -----------------------------------------------------
    async function changePassword() {
      busy.value = true;
      try {
        if (passwordForm.value.new_password !== passwordForm.value.confirm) {
          throw new Error("the two new passwords do not match");
        }
        await api("/account/password", {
          method: "POST",
          body: JSON.stringify({
            current_password: passwordForm.value.current_password,
            new_password: passwordForm.value.new_password,
          }),
        });
        passwordForm.value = { current_password: "", new_password: "", confirm: "" };
        flash("password changed; other logins for this account were signed out", "ok");
      } catch (error) {
        flash(error.message || "could not change the password", "error");
      } finally {
        busy.value = false;
      }
    }

    async function loadMyTokens() {
      try {
        const body = await api("/account/tokens");
        myTokens.value = body.tokens || [];
      } catch (error) {
        myTokens.value = [];
      }
    }

    async function mintToken() {
      busy.value = true;
      try {
        const body = await api("/account/tokens", {
          method: "POST",
          body: JSON.stringify({
            label: tokenForm.value.label.trim() || "api token",
            expires_in_days: tokenForm.value.expires_in_days || null,
          }),
        });
        newSecret.value = body.token;
        tokenForm.value = { label: "", expires_in_days: null };
        await loadMyTokens();
      } catch (error) {
        flash(error.message || "could not create the token", "error");
      } finally {
        busy.value = false;
      }
    }

    async function revokeMyToken(token) {
      try {
        await api(`/account/tokens/${token.id}`, { method: "DELETE" });
        flash(`token ${token.label} revoked`, "ok");
        await loadMyTokens();
      } catch (error) {
        flash(error.message || "could not revoke the token", "error");
      }
    }

    function connect() {
      const scheme = window.location.protocol === "https:" ? "wss" : "ws";
      socket = new WebSocket(`${scheme}://${window.location.host}/ws/detections`);

      socket.onopen = () => {
        wsConnected.value = true;
      };

      socket.onclose = () => {
        wsConnected.value = false;
        window.setTimeout(connect, 3000);
      };

      socket.onerror = () => {
        wsConnected.value = false;
      };

      socket.onmessage = (event) => {
        const payload = JSON.parse(event.data);

        if (payload.type === "hello") {
          pipelineRunning.value = Boolean(payload.pipeline && payload.pipeline.running);
          return;
        }
        if (payload.type === "unavailable") {
          pipelineRunning.value = false;
          return;
        }
        if (payload.type === "tracks") {
          // Tracked boxes arrive at the camera rate, between the (slow) inferences.
          tracks.value = payload.tracks || [];
          scheduleDraw();
          return;
        }
        if (payload.type === "presence") {
          // The station question, answered from the same inference boxes. It arrives
          // with the detections, so the badge and the boxes always describe one frame.
          presence.value = payload;
          return;
        }

        const metadata = payload.metadata || {};
        lastFrameNumber.value = metadata.frame_number ?? lastFrameNumber.value;
        detections.value = payload.detections || [];
        timings.value = payload.timings || null;
        scheduleDraw();

        resultTimes.push(performance.now());
        if (resultTimes.length > 30) resultTimes.shift();
        if (resultTimes.length > 1) {
          const span = (resultTimes[resultTimes.length - 1] - resultTimes[0]) / 1000;
          resultFps.value = span > 0 ? (resultTimes.length - 1) / span : 0;
        }

        history.value.unshift({
          frame: metadata.frame_number,
          summary: summarise(detections.value),
          inference: payload.timings && payload.timings.inference_ms
            ? `${payload.timings.inference_ms.toFixed(0)} ms`
            : "-",
        });
        history.value = history.value.slice(0, 8);
      };
    }

    onMounted(async () => {
      try {
        await loadStatus();
      } catch (error) {
        authenticated.value = false;
      }
      window.addEventListener("keydown", onKeydown);
      if (!authenticated.value) return;
      if (view.value !== "dashboard") return;
      await refreshCameras();
      await loadPrompts();
      await loadGeometry();
      startStream();
      connect();
      pollHealth();
      healthTimer = window.setInterval(pollHealth, 2000);
      window.addEventListener("resize", resizeOverlay);
      window.addEventListener("keydown", onKeydown);
    });

    onBeforeUnmount(() => {
      window.removeEventListener("resize", resizeOverlay);
      window.removeEventListener("keydown", onKeydown);
      window.clearInterval(healthTimer);
      window.clearTimeout(retryTimer);
      if (socket) socket.close();
    });

    return {
      authenticated,
      identity,
      status,
      view,
      busy,
      loginForm,
      bootstrapForm,
      operatorNames,
      loginHint,
      links,
      operators,
      sessions,
      tokens,
      operatorForm,
      myTokens,
      tokenForm,
      passwordForm,
      changePassword,
      newSecret,
      signInAccount,
      searchOperators,
      bootstrapAdmin,
      loadStatus,
      loadAdmin,
      createOperator,
      revokeOperator,
      revokeSession,
      revokeAnyToken,
      loadMyTokens,
      mintToken,
      revokeMyToken,
      shortTime,
      signOut,
      cameras,
      cameraId,
      newCameraId,
      showRegistry,
      scanning,
      scanned,
      discovery,
      register,
      registering,
      registryHint,
      toggleRegistry,
      scanCameras,
      useSource,
      registerCamera,
      activateCamera,
      probeCamera,
      deleteCamera,
      deleting,
      tracks,
      tracking,
      presence,
      frameAge,
      liveState,
      pollHealth,
      robot,
      robotDevices,
      robotHint,
      robotBusy,
      robotMessage,
      robotMessageKind,
      targetForm,
      cameraGeometry,
      geometryForm,
      geometryBusy,
      geometryDirty,
      loadGeometry,
      saveGeometry,
      refreshRobot,
      toggleArm,
      toggleStream,
      connectRobot,
      discoverRobot,
      selectRobot,
      testRobot,
      robotSkipped,
      retryStream,
      queries,
      applied,
      detections,
      history,
      modal,
      openModal,
      closeModal,
      timings,
      lastFrameNumber,
      wsConnected,
      pipelineRunning,
      streaming,
      streamError,
      saving,
      message,
      messageKind,
      resultFps,
      viewport,
      overlay,
      streamUrl,
      colourFor,
      addCamera,
      addQuery,
      onCameraChange,
      onFeedLoad,
      onFeedError,
      loadPrompts,
      savePrompts,
      clearPrompts,
      startStream,
    };
  },
}).mount("#app");
