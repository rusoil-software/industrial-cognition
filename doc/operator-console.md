# Operator Console (Vue 3)

The System User's view of the cell: the camera image with detection overlays, and the
cognition task for each camera - a set of objects, each with its own confidence
threshold.

```
browser  ──<img src=/cameras/{id}/stream>──►  MJPEG preview (what the camera sees now)
         ──<ws  /ws/detections>────────────►  boxes + confidences (what was analysed)
         ──PUT /cameras/{id}/prompt────────►  the cognition task
```

## Why it looks like this

**No build step.** `ui/` is `index.html`, `app.js`, `styles.css` and a vendored
`vendor/vue.global.prod.js` (Vue 3.5, MIT). A Vite project would add a Node toolchain to
the image and a build step to CI for a single view over three endpoints. It is written
so the component can move into a single-file component unchanged.

**MJPEG for video, WebSocket for results.** `multipart/x-mixed-replace` renders in a
plain `<img>` with no JavaScript decoding, no WebRTC and no HLS. Detections arrive
separately on the existing `/ws/detections`, carrying `metadata.frame_number`.

**The overlay is honest about latency.** The preview is "now" and the boxes are "the last
analysed frame" - on CPU that is an ~15 s gap. The UI shows the frame number and the
inference/queue timings instead of pretending the two are synchronised, because
pretending would make a correct system look broken.

**One box per object.** Tracked boxes (solid) follow the object between inferences; a dashed
box means the tracker lost the object and is extrapolating. The last inference is drawn only
when there are no tracks at all: an inference box is a whole inference old (seconds on CPU), so
painting it over the live frame produced two boxes that never coincided, which read as broken
tracking. When detection and tracking disagree, the detection is the answer.
See `doc/vision-pipeline.md` §18.

**The part at the station.** When the deployment describes a station (`PRESENCE_ENABLED`), the
top bar gains one more badge: `part present` (green) or `no part` (red), with the reason in the
tooltip when nothing qualifies (`area 0.2484 > 0.2000 (a table, not the part)`). It answers a
different question from the boxes on the video - the boxes say what the model sees, this says
whether what it sees is a part at the station - and it is computed from the same boxes, so a
green badge never appears next to an empty table. A failed inference updates neither, so a slow
frame cannot read as "the part is gone". See `doc/vision-pipeline.md` §19.2.

**Liveness is a number, not an image.** A browser keeps the last MJPEG frame on screen when
the stream stops, so the console polls `/status` every 2 s and shows the age of the newest
captured frame in a badge (`live · 0.4s`, `stale · 12.1s`, `camera offline`,
`waiting for a frame`, `capturing another camera`). The staleness budget comes from the API
(`latest_frame.stale_after_seconds` = three capture intervals, at least 5 s), so a slow dev
replay is not misreported as dead. The stream itself ends after `STREAM_IDLE_TIMEOUT` (15 s)
of silence, which is what makes the browser raise `onerror` and the console retry.

**The robot panel answers "is anything arriving on the bus".** It appears only when the
deployment has a robot configured (`/status` carries a `robot` section with `enabled`), sits
under the task panel, and shows the facts an operator needs before trusting the link -
connected, streaming, armed - plus the publication and skip/refusal counters and the last
command with its reason.

The panel has **two switches that answer different questions**. *Start/pause stream* decides
whether the tracked objects of every frame are written to the controller at all; it starts
paused after every restart, and it is the switch to use while commissioning a PLC, because the
controller gets the cell's contents without the arm being allowed to act on them. *Arm/disarm*
decides whether the arm may move on a detection; it is never automatic, and does not survive a
restart, because a service that re-arms itself after a crash is a service that can move
machinery without anyone present. The rest of the acts are discover, select, and a manual
**host/port** field for a controller that discovery cannot find - discovery only sweeps the
hosts the deployment was configured with, so a PLC on another subnet is typed in. "Test move"
writes one synthetic target through the same bridge the pipeline uses and reads the registers
back, which is the shortest honest answer to whether the controller is really there. The panel
is read from the same `/status` poll as the liveness badge, so it cannot claim a link is up
while the service is down. See `doc/robot-integration.md`.

**The geometry block in that panel is what makes the millimetres true.** Two numbers - the
camera height above the floor and its horizontal field of view - are all a top-down cell needs
to turn a box in the frame into millimetres on the floor (`PUT /settings/camera`, stored in
`system_metadata`, so it survives a restart). The panel shows the resulting floor extent next
to the input, and marks it *not measured yet* while the value is still the 2.5 m / 60°
placeholder a fresh install starts with. Nothing else in the pipeline reads those numbers: a
wrong height does not break detection, it silently shrinks or stretches every coordinate the
PLC receives, which is exactly the failure that is invisible in the picture and obvious on the
robot. Save it once the camera is mounted; the default is within 4 % of the 3000 mm the
pre-v2 code assumed as a constant, so an existing calibration is not invalidated by the
upgrade. Field by field: `doc/modbus-block.md` §4.

## Endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /ui/` | the console (static mount) |
| `GET /cameras` | cameras, whether each is capturing, its queries, frame age and `streaming` |
| `GET /cameras/{id}/snapshot` | the last JPEG the inference actually saw |
| `GET /cameras/{id}/stream` | MJPEG preview, `STREAM_FPS` (10), closes when capture stops |
| `GET /cameras/{id}/stats` | pipeline, throughput and fan-out snapshot |
| `GET /status` | pipeline + registry + tracking + presence state (drives the live badge) |
| `WS /ws/detections` | results as they complete, plus `{"type": "tracks"}` and `{"type": "presence"}` |
| `PUT/GET/DELETE /cameras/{id}/prompt` | the cognition task |
| `DELETE /cameras/{id}` | forget a camera **and** its cognition task |

## Running it without a camera

`CAMERA_SOURCE` accepts `replay:/path/to/still.jpg` (`src/camera/sources.py`). The frame
loop, the queue, the worker, the WebSocket and the UI all run for real; only the pixels
are synthetic, with a slow pan (24 px amplitude, one sweep per 60 captured frames) so
consecutive frames differ and the preview visibly moves. Run capture at a few frames per
second - the dev overlay uses `CAMERA_FPS=5` - otherwise the console is a slideshow of one
frame every several seconds, which looks exactly like a stalled camera. The source
logs `replaying ... as a camera: frames are a still image, not live video`, and
`GET /cameras` reports the pipeline as running - there is no hidden fallback, and an
unopenable source is reported rather than replaced with fake frames.

The dev overlay runs it in the `camera` Deployment against
`/app/assets/images/roboflow_test_detect_human_robot.webp` at `CAMERA_FPS=0.2`.

**The console must be opened against the pod that captures.** The latest-frame buffer
lives in the capturing process, so `/cameras/{id}/snapshot` and `/stream` answer `503`
on a pod with capture disabled. The `camera` Deployment runs the same application, so it
serves the whole console; either point the ingress at it, or co-locate capture with the
API. Both pods share the database, so a task set from either applies to both.

```sh
# Windows, first run: builds both images, deploys, migrates, then opens the console
./install.cmd

# Windows, every run after that: restores Docker and minikube if they are down, puts the
# stack back if the node came back empty, then opens the console - never downloads
./console.cmd            # == scripts/console.ps1 (port-forwards svc/api, never a pod)

# POSIX: the installer still does the whole sequence
./install.sh
./scripts/console.sh     # port-forwards svc/api, never a pod
```

**`console` restores, `install` builds.** They used to be one command in practice: if
Docker Desktop was off, or minikube had been stopped with the machine, `console.cmd` failed
with "run `install.ps1`" - and the installer rebuilt and re-deployed to fix a container
that only needed starting. Now `console.cmd` starts the engine and the existing node
itself, runs `cluster-doctor.ps1 -Fix`, and, if the node came back with nothing in it,
re-applies the overlay and reloads the images that are already in the local Docker daemon.
It touches the network in neither case: `install.cmd` is the only entry point allowed to
pull anything. `-NoRestore` keeps the old, strictly read-only behaviour.


## What the live run fixed

Four real bugs, none visible from a unit test:

1. **Redis auth.** The ConfigMap's `CELERY_RESULT_BACKEND` has no password while Redis
   runs with `--requirepass`. Only `api` and `vision` overrode it; the `camera` pod - the
   one that submits frames - crash-looped on its first dispatch with
   `redis.exceptions.AuthenticationError`. Now `camera` and `robot` override it too.
2. **In-flight window leak.** Purging the broker queue left two tasks that could never
   return, so `AsyncResult.ready()` stayed false, the window stayed full and *every*
   subsequent frame was shed - a permanent stall from one lost message. The dispatcher
   now expires entries older than `task_timeout_ms` (default 180 s) and counts them as
   failures.
3. **Fractional capture rates.** `CAMERA_FPS=0.2` (one frame per five seconds, which is
   what CPU inference supports) crashed startup because FPS was parsed as `int`, which
   rounds it to zero. `RunnerConfig.target_fps` is now a float.
4. **In-flight sizing.** With 11 s inference and a 64-frame window, the newest frame
   waited ~10 minutes (`queue_ms` 353 s observed). The window must be sized from
   capacity: `PIPELINE_MAX_IN_FLIGHT=2` brought `queue_ms` to 7 ms.

## Verified

Against the live cluster, on the real photograph: console assets served (Vue 158 KB),
`/cameras` reports the camera capturing, `PUT` accepts three queries with thresholds,
`/snapshot` returns a 120 KB JPEG whose last bytes decode, `/stream` speaks multipart,
and `/ws/detections` delivered **5 detections for one frame** - `{cardboard box: 2,
robot: 2, person: 1}` - with `queue_ms` 7 and `e2e` 15 s on CPU.

Freshness and tracking, verified 2026-10-20 in minikube against the RTSP test publisher:
`/status` reported `latest_frame {frame_number: 22, age_seconds: 0.53,
stale_after_seconds: 5.0}` and `tracking {enabled: true, tracker: "kcf", tracks: 4,
seeded: 7, updated: 23, lost: 0}`, and a WebSocket listener saw 6 `tracks` messages in
30 s with `track_id`, `object_type`, normalised geometry, `age` and `stale` for
`robot 0.2745`, `robot 0.2687` and `person 0.2197`. The publisher, which used to drop a
client at 30 s, kept one for 75 s and 711 frames. (The tracker in that run was the OpenCV KCF
implementation; it has since been replaced by ByteTrack, so `tracking.tracker` now reads
`bytetrack` — see `doc/tracking-and-backends.md`.)

## Not built yet

No multi-camera view (one camera per page; the registry lists many, the stage shows one).
No historical playback or result persistence in the UI. No zone/area constraints per query -
deliberately deferred. No server-side overlay rendering (boxes are drawn in the browser, so a
second viewer costs one MJPEG stream each).

## The console runs in its own container

Since 2026-11-29 the Operator Console is a third image (`industrial-cognition/ui`,
`ui/Dockerfile`, nginx 1.27-alpine) served by Deployment/Service `console`
(Service port 80 -> container 8080). It is not baked into the API image:

* it changes on a different cadence -- a stylesheet fix must not rebuild the 3.5 GB
  worker or restart the pipeline;
* an operator can still reach a *stale* console that explains the outage while the
  API pod is crash-looping, which is exactly when the console matters;
* it has no Python dependency at all.

`ui/nginx.conf` serves the static files and proxies the API path list
(`/health`, `/readyz`, `/status`, `/auth`, `/cameras`, `/robot`, `/settings`,
`/metrics`, `/ws/`) so the console and the API share one origin and the session
cookie simply works. Two things in that file are load-bearing and easy to undo:

* `proxy_buffering off` on the proxied paths -- without it the MJPEG preview waits
  for a buffer that never fills;
* the literal upstream `api:80` (the *Service* port, not the container's 8000). A
  variable upstream looks tidier but is resolved without the pod's search domains
  and answers 502 on every proxied path while `/` still renders.

`scripts/console.ps1` now forwards `svc/console` by default (`-Service` is still
there for anyone who wants the API directly).

## One page, or as close as the screen allows

The dashboard is a 3-row grid (`header / board / footer`) sized to `100dvh`, so the
page itself never scrolls; only the rail scrolls, and on the sizes below it does not
need to.

| Screen | Behaviour |
| --- | --- |
| >= 1800 px wide (wide, ultrawide) | one row: video + two rail columns side by side |
| 1100-1799 px (standard desktop) | video + one rail column, everything visible at 900 px tall and up |
| <= 1050 px tall | the collapsible hints collapse away, panel padding tightens |
| 900-1099 px wide (tablet landscape) | video band on top, two rail panels side by side below; the page scrolls |
| <= 899 px (tablet portrait) | the page scrolls; the viewport keeps 46vh so the video is still usable |
| <= 599 px (mobile) | 38vh viewport, smaller pills, single column |

Verified with headless Edge screenshots at 2560x1080, 1920x1080, 1440x900,
1280x1024, 1024x768, 768x1024 and 390x844. At 1280x1024 and above the whole console
(cognition task, robot link, controller, counters, camera geometry, last command) is
visible without scrolling; the two-up counter pairs and the hidden hints exist for
exactly that screen height.
## Setup lives in dialogs, state stays on the dashboard

As of 2026-11-29 the panels carry only what an operator reads while watching: the
applied task, the newest result, the link flags, the counters and the last command.
Everything that is set once and then left alone moved into one of three dialogs, which
is what keeps the dashboard on one screen at 1280x1024 without shrinking the type.

| Dialog | Opens from | Holds |
| --- | --- | --- |
| Cognition task | `new task` | the query editor, one threshold per object, save / reload |
| All results | `all results (n)` under the newest result | every processed frame, newest first |
| Robot link settings | `link settings` under the controller | host/port, discovery results, camera height and field of view |

The panel keeps `new task`, `reload` and `clear`: `clear` is a real `DELETE`, not an
editor reset, so it does not belong behind an extra click. `Escape` closes the open
dialog, as does clicking the backdrop, and nothing is saved implicitly — closing a
dialog discards an unsaved edit on purpose.

`console.ps1` and the token login both land on `/`. The console container serves the
dashboard at `/` and proxies only the API prefixes, so a redirect to the API's legacy
`/ui/` mount would 404; `LOGIN_REDIRECT` (set to `/` in the API Deployment) is what
keeps the single-image fallback usable without teaching the console container to
serve `/ui/`.

## Access control

The console is not one door any more. \/auth/status\ tells the page who is
asking, and the page decides where to go:

| identity | how it is recognised | what it sees |
| --- | --- | --- |
| **station** | the request comes from \127.0.0.1\/\::1\ (the machine the system runs on) | the dashboard, no login, no account |
| **operator** | username + password, then a session cookie carrying \sid\ | the dashboard |
| **admin** | the same, with \ole = admin\ | the administration page |

The station is deliberately the weakest identity: it can watch and drive the
robot, but it cannot create accounts and cannot mint API tokens - that is the
whole reason a separate login exists. If the console is reached over the
network, the first page is the login form; operators are issued a username and
password by an administrator (there is no self-registration), and the form
suggests existing usernames with a searchable picker.

* **Administration page** - links to Prometheus, Grafana, Loki, RabbitMQ and the
  object storage console (a row is greyed out until its \SERVICE_LINK_*\
  variable names a URL); the accounts table with a \
ew operator\ dialog; the
  live sessions table (address and timestamps); the API tokens table. Every row
  can be revoked, and revoking a session takes effect on the next request
  because the guard re-reads the row.
* **Operators** reach their own tokens through \my API tokens\ in the top bar -
  the secret is shown once, because only its SHA-256 is stored.
* **Machine callers** must present a token: an anonymous read on any data path
  answers \401\. \Authorization: Bearer <token>\ and \X-API-Key\ both work, and
  \?token=\ is accepted only where a header cannot be set (the WebSocket
  handshake).

The old deployment-token path is still accepted for the local console link
(\GET /auth/login?token=<AUTH_TOKEN>\), but it establishes a *station* cookie:
it cannot be used to become an administrator.
## Reaching the console from another machine (TLS)

By default the console is private: it is forwarded to 127.0.0.1 and nothing on
the network can see it. Two flags change that, and both are decided at install
time:

```
install.cmd --lan                 # issue a certificate, expose the console over HTTPS
install.cmd --lan --rotate-tls    # re-issue it (new machine name, new address, expiry)
install.cmd --no-lan              # take it back off the network
console.cmd --lan                 # print/forward the https:// links instead of localhost
```

**What is exposed is one origin.** The ingress routes everything to the console
container, which proxies the API on the same origin, so the browser sees exactly
https://<box>/ - no second port, no CORS, and the session cookie belongs to one
origin only.

**The certificate is the deployment's own.** scripts/tls-selfsigned.ps1 mints an
internal CA and a server certificate whose subject names cover the machine name,
localhost, 127.0.0.1 and **every IPv4 address the box answers on**, so a
browser that reaches it by address verifies it too. Import the CA once per client
and the warnings stop:

```
kubectl -n cogni-ns get secret industrial-cognition-tls-ca --template='{{index .data "ca.crt"}}' | base64 -d > cogni-ca.crt
```

**Nothing is served over plain HTTP on the network.** The console container's
plain listener on 8080 is reachable only through kubectl port-forward (the
station) and by the readiness probe; the ingress sets ssl-redirect: "true", so
an http:// request is answered with a redirect, not a page.

**Prerequisite:** an ingress controller. install.cmd --lan checks for one and
warns if it is missing:

```
minikube addons enable ingress      # once; the controller image is downloaded once
```

On the docker driver a NodePort is not reachable from the host, so
console.cmd --lan forwards the controller itself on  .0.0.0:<port> - that
forward *is* the LAN path on a single-machine deployment. Allow the port through
the firewall for the profile you are on:

```
New-NetFirewallRule -DisplayName "cogni console" -Direction Inbound -Protocol TCP -LocalPort 8443 -Action Allow -Profile Private
```