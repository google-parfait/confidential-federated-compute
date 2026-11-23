# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

# Exposes the root module's `@federated_language_jax` `http_archive` at
# `@@//third_party/federated_language:federated_language_jax` so that patched
# BUILD files inside `@@federated-compute+` (where `@federated_language_jax` is
# not in scope under Bzlmod repo visibility) can depend on it.
alias(
    name = "federated_language_jax",
    actual = "@federated_language_jax//federated_language_jax",
)
