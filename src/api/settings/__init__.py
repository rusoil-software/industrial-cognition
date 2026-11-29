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
"""Deployment settings that an operator can change without a rebuild.

Only settings that are *measurements* live here - today that is the camera
geometry (`doc/modbus-block.md` §4). A setting belongs here when the correct
value is a property of the installed cell rather than of the software, and when
getting it wrong moves millimetres; everything else stays in the ConfigMap where
it is reviewable in a pull request.

`doc/conventions.md` asks for domain isolation, so this module is a package of
its own rather than another corner of `src/api/cameras`.
"""
