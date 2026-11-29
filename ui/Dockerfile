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
# date   : 2026-Nov-29
# ==============================================================================
#
# The Operator Console image: nginx serving ui/ and proxying the API paths.
#
# It is a separate image from the API on purpose. The console changes on a
# different cadence from the pipeline (a CSS fix should not rebuild a 3.5 GB
# worker), it needs no Python at all, and keeping it last in the pod's own
# lifecycle means an operator can still reach a *stale* console that explains
# the outage when the API pod itself is crash-looping.
#
# Build from the repository root:
#   docker build -f ui/Dockerfile -t industrial-cognition/ui:dev .
FROM nginx:1.27-alpine

# The stock nginx config is a single `include conf.d/*.conf` server block; our
# file replaces it wholesale rather than adding a second server (two servers
# both listening on :80 with a default root is how "why is the console empty"
# tickets are born).
COPY ui/nginx.conf /etc/nginx/conf.d/default.conf

COPY ui/index.html /usr/share/nginx/html/index.html
COPY ui/app.js /usr/share/nginx/html/app.js
COPY ui/styles.css /usr/share/nginx/html/styles.css
COPY ui/vendor/ /usr/share/nginx/html/vendor/

# Read-only root filesystem: nginx writes its pid and temp bodies into these
# two paths, so they are the only writable mounts the deployment needs.
#
# `/run` and `/var/run` are the same directory on Alpine (one is a symlink), and
# the stock nginx.conf writes its pid to /run/nginx.pid -- chowning only
# /var/run leaves /run itself owned by root, and nginx exits with
# `open() "/run/nginx.pid" failed (13: Permission denied)`.
RUN mkdir -p /var/cache/nginx /run/nginx \
 && chown -R nginx:nginx /var/cache/nginx /run /var/run /usr/share/nginx/html

USER nginx
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD wget -q -O /dev/null http://127.0.0.1:8080/ || exit 1
