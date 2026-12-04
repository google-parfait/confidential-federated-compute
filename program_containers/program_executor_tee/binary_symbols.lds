/*
 * Copyright 2026 Google LLC.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Symbol version script for program container executables.
 *
 * This script hides all dynamic symbols by default. In non-sanitizer builds,
 * executables export zero dynamic symbols. In UBSan builds, Clang can pass
 * --export-dynamic to the linker even when linkstatic = True. This allowlist
 * keeps UBSan runtime symbols visible to dynamically loaded libraries while
 * hiding statically linked dependencies (such as Abseil, gRPC, and Protobuf)
 * so they do not collide with prebuilt Python extensions.
 *
 * All Python-embedding targets here are tagged noasan and do not run under
 * TSan, so ASan and TSan entries are omitted intentionally. If ASan or TSan
 * is enabled later, missing runtime exports will fail loudly at link time
 * instead of silently losing interceptor coverage.
 *
 * Note: Hiding dynamic symbols removes .dynsym entries, so production builds
 * must keep .symtab and .strtab (use -Wl,-S, not -Wl,-s) to preserve function
 * names in CHECK and LOG(FATAL) stack traces.
 */
{
  global:
    /*
     * Only UBSan builds use these entries. Non-sanitizer builds do not use,
     * define, or export any of these symbols.
     */
    __ubsan_*;
    __sanitizer_*;
  /* Hide all other symbols. */
  local:
    *;
};
