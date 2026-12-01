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
# date   : 2026-Dec-1
# ==============================================================================
# Access control: the station, the network, roles and API tokens
#
# Status: implemented 2026-Dec-1. The single shared token this replaces is
# `doc/operator-console.md` history; `AUTH_TOKEN` survives only as the one-time
# bootstrap secret printed in the terminal.
#
# ---
#
# ## 1. The problem this solves
#
# Until now one secret (`AUTH_TOKEN`) meant "may a browser see this machine at
# all". That is enough for a console on the station itself and wrong the moment
# the dashboard is reachable from the plant network:
#
# * everybody shares one password, so a dismissal is not possible;
# * nobody knows who is currently looking at the cell;
# * a script that reads `/status` cannot be told apart from a person;
# * there is no way to say "this person may operate, that person may also
#   administer".
#
# The replacement has three kinds of caller and two roles.
#
# ## 2. Identities
#
# | Identity | How it is recognised | What it may do |
# | --- | --- | --- |
# | **station** | request arrives from loopback (the machine the system runs on) | the dashboard, nothing else: no administration, no API tokens |
# | **operator** | username + password login, then a session cookie | the dashboard, own API tokens |
# | **admin** | same login, `role = admin` | the dashboard, the admin page, everybody's sessions and tokens |
#
# Loopback means `127.0.0.1` / `::1`, taken from `X-Real-IP` when the console
# container proxies the request (nginx sets it) and from the socket otherwise.
# The station therefore needs no login, and a laptop on the same wired network
# gets the login page instead - which is exactly the rule the plant asked for.
#
# **The station is deliberately less powerful than a logged-in operator.** It can
# watch the cell, and that is all. Creating an API token or revoking somebody
# else's session requires a real login, so an unattended console cannot be used
# to mint credentials.
#
# ## 3. First run
#
# The `operators` table starts empty. While it is empty the API reports
# `bootstrap: true` and accepts **one** action from the station: creating the
# first administrator (`POST /admin/bootstrap`). That request is refused as soon
# as any operator exists, so the window closes by itself the moment the first
# account is made. There is no separate registration page and never will be:
# operators are created by an administrator, and the administrator is created
# once, locally, by whoever installed the system.
#
# ## 4. Sessions
#
# A login writes a row into `sessions` with the client IP, the user agent and an
# expiry, and sets an HttpOnly cookie holding a JWT whose only interesting claim
# is the session id. The guard re-reads that row on every request, which is what
# makes revocation immediate: deleting or revoking the row logs the browser out
# on its next click, without waiting for the JWT to expire.
#
# Why a cookie and not a bearer header: the browser sends it on the three things
# that cannot carry custom headers - `<img src>` (the MJPEG preview),
# `WebSocket`, and `fetch` - which is the same reason the previous design used a
# cookie (`src/api/auth.py` keeps that argument).
#
# ## 5. API tokens
#
# An operator (or an administrator) can mint a token from the dashboard. The
# secret is shown **once**, in the response to the creating request; the database
# stores only its SHA-256, so losing it means minting another one.
#
# ```
# curl -H "X-API-Key: ic_3f9c..." http://cell.local:8000/status
# curl -H "Authorization: Bearer ic_3f9c..." http://cell.local:8000/status
# ```
#
# A token is bound to the operator who made it and dies with that operator. It is
# revoked from the same dialog, or from the admin page. `last_used_at` is updated
# at most once a minute per token: a busy client would otherwise turn every read
# into a write.
#
# ## 6. What is refused without a credential
#
# Everything except the handful of paths that cannot carry one:
#
# | Path | Why it is public |
# | --- | --- |
# | `/health`, `/readyz` | kubelet probes carry no headers |
# | `/metrics` | Prometheus scrapes pod IPs (`doc/observability.md` §2.2) |
# | `/auth/login`, `/auth/status`, `/auth/operators` | the login page itself |
# | `/docs`, `/openapi.json`, `/redoc` | only when `DOCS_ENABLED=1`, off by default |
# | `/`, `/app.js`, `/styles.css`, `/vendor/*` | the bundle; it contains no data |
#
# The username picker (`/auth/operators`) returns usernames only - no roles, no
# timestamps, no counts - because it is fetched before anyone has logged in.
#
# ## 7. The console token is per installation
#
# `install.ps1` used to deploy the committed sample token. `Ensure-Secrets` now
# generates `AUTH_TOKEN` the same way it already generated `JWT_SECRET`: 32 random
# bytes rendered as 64 hex characters. `scripts/console.ps1` prints that token, so
# the URL in the terminal is unguessable and different on every machine. The
# sample file keeps a placeholder that `Ensure-Secrets` replaces on first run.
#
# ## 8. Reaching the console from the network
#
# The console container is published on a NodePort (`k8s/overlays/dev/patches/
# api-nodeport.yaml`); a plant LAN reaches it by the station's address and that
# port. The station itself opens `http://127.0.0.1:<port>/` and is recognised as
# the station; every other client is shown the login page. TLS is out of scope for
# the plant network as agreed, so the session cookie is `Secure` only when
# `AUTH_COOKIE_SECURE=1` - do not set it behind plain HTTP, or the browser drops
# the cookie and the login appears to do nothing.
#
# ## 9. Not covered
#
# * No password reset, no password change from the UI (an administrator recreates
#   the account). A password change flow needs an audit trail worth the name.
# * No per-camera or per-endpoint authorisation: an operator may read every
#   endpoint the dashboard uses.
# * No audit log of reads, only of logins and token use, because the frame rate
#   would make an audit log a storage problem rather than a security one.
# * No TLS termination.

## The installation token

AUTH_TOKEN is 64 hexadecimal characters (32 random bytes), generated by
install.ps1 when k8s/base/secrets.env is first created. It is the value that
goes in the console link, and the GET /auth/login?token= exchange accepts it
**from loopback only** - any other peer is refused, so a stolen link is a link
to the login page, not to a session.

A checkout older than this rule still carries AUTH_TOKEN=cogni-dev-console-token.
install.ps1 rotates that placeholder on the next run (it invalidates old links,
nothing in the database), and the value in the file is the only place to read the
current one.

**The link's scheme follows the forward.** Private mode prints
http://127.0.0.1:<port>/...; console.cmd --lan terminates TLS at the ingress
controller, so it prints https:// - an http:// link there is answered with
"400 Bad Request - the plain HTTP request was sent to an HTTPS port".