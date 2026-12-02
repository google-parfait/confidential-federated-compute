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
 * Symbol version script for pybind11 Python extension shared libraries.
 *
 * This script exports only the Python module initialization entry point
 * (PyInit_*). Hiding all other symbols from statically linked dependencies
 * prevents symbol collisions with other Python extensions, removes large
 * dynamic symbol and string tables, and allows --gc-sections to remove
 * unreachable code and data.
 *
 * Note: Hiding dynamic symbols removes .dynsym entries, so production builds
 * must keep .symtab and .strtab (use -Wl,-S, not -Wl,-s) to preserve function
 * names in CHECK and LOG(FATAL) stack traces.
 */
{
  global:
    PyInit_*;
  /* Hide all other symbols. */
  local:
    *;
};
