# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared linker flags and symbol allowlist inputs for program containers."""

# Symbol allowlist version scripts to pass via additional_linker_inputs.
BINARY_SYMBOLS = Label("//program_executor_tee:binary_symbols.lds")
PYBIND_SYMBOLS = Label("//program_executor_tee:pybind_symbols.lds")

_COMMON_LINKOPTS = [
    "-Wl,--gc-sections",
    # Hide linker-synthesized __start_*/__stop_* section bounds so shared
    # objects do not export them (recommended by GNU ld over legacy protected).
    "-Wl,-z,start-stop-visibility=hidden",
]

# Linker flags for all program container executables and Python-embedding C++
# tests. Targets using cc_binary default to linkstatic = True, whereas cc_test
# targets must set linkstatic = True explicitly. Pair with
# additional_linker_inputs = [BINARY_SYMBOLS]. Hides static dependency symbols
# so UBSan builds with --export-dynamic do not collide with PyPI wheels.
BINARY_LINKOPTS = _COMMON_LINKOPTS + [
    "-Wl,--version-script=$(execpath %s)" % BINARY_SYMBOLS,
]

# Linker flags for all pybind_extension shared libraries, including test-only
# extensions (paired with additional_linker_inputs = [PYBIND_SYMBOLS]). Exports
# only PyInit_*, shrinks dynamic symbol tables, and lets --gc-sections remove
# unreachable code and data.
PYBIND_LINKOPTS = _COMMON_LINKOPTS + [
    "-Wl,--version-script=$(execpath %s)" % PYBIND_SYMBOLS,
]

# Strips DWARF debug info (-Wl,-S) in -c opt builds while intentionally
# keeping .symtab and .strtab. Once dynamic symbols are hidden by the version
# script, .symtab and .strtab are the only source of function names for CHECK
# and LOG(FATAL) stack traces, so do not use -Wl,-s here. Bazel passes -Wl,-S
# automatically when --strip=always is set, whereas --strip=sometimes (the
# default) does not strip in -c opt builds. Add this only to production
# binaries and production pybind_extension libraries shipped in containers.
# Omit it on cc_test targets and test-only extensions so test failures keep
# debug info as well. Pass --strip=never (for example,
# -c opt --copt=-gmlt --strip=never) to keep DWARF debug info in -c opt builds.
STRIP_OPT_LINKOPTS = select({
    Label("//program_executor_tee:opt_mode_no_strip"): [],
    Label("//program_executor_tee:opt_mode"): ["-Wl,-S"],
    "//conditions:default": [],
})
