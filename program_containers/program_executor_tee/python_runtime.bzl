# Copyright 2025 Google LLC.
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

"""Define rule enabling python execution with external dependencies."""

load("@bazel_skylib//lib:paths.bzl", "paths")
load("@rules_python//python:defs.bzl", "PyInfo")

def _trusted_runtime_impl(ctx):
    """Implementation of trusted_py_runtime rule."""
    py3_runtime = ctx.toolchains["@rules_python//python:toolchain_type"].py3_runtime

    # Collect runfiles from the py3_runtime and the provided py deps.
    dep_runfiles = [dep[DefaultInfo].default_runfiles for dep in ctx.attr.py_deps]
    runfiles = ctx.runfiles(files = py3_runtime.files.to_list()).merge_all(dep_runfiles)

    py_home = paths.dirname(paths.dirname(py3_runtime.interpreter.short_path)) + "/"
    py_repo_root = (
        py3_runtime.interpreter.short_path[3:].split("/")[0] if py3_runtime.interpreter.short_path.startswith("../") else ""
    )

    # Construct PYTHONPATH relative to <runfiles>/<workspace_name> from the
    # main repo ("."), explicit import roots (such as pip wheels), and external
    # source/extension repository roots.
    py_infos = [dep[PyInfo] for dep in ctx.attr.py_deps]
    imports = depset(transitive = [info.imports for info in py_infos]).to_list()
    repository_roots = {}
    for source in depset(transitive = [info.transitive_sources for info in py_infos]).to_list():
        if source.short_path.startswith("../"):
            repository_roots[source.short_path[3:].split("/")[0]] = True
    for dep in ctx.attr.py_deps:
        for file in dep[DefaultInfo].default_runfiles.files.to_list():
            if file.extension in ("py", "so", "pyd") and file.short_path.startswith("../"):
                root = file.short_path[3:].split("/")[0]
                if root != py_repo_root:
                    repository_roots[root] = True

    python_path_entries = ["."]
    for path in imports:
        python_path_entries.append("../" + path)
    for root in sorted(repository_roots.keys()):
        if not [i for i in imports if i == root or i.startswith(root + "/")]:
            python_path_entries.append("../" + root)
    python_path = ":".join(python_path_entries)

    return [
        DefaultInfo(runfiles = runfiles),
        # A collection of environment variables that should be set using the
        # `env` attribute in a cc_binary or cc_test rule that is depending on
        # a trusted_py_runtime target via the `toolchains` attribute.
        platform_common.TemplateVariableInfo({
            "PYTHONPATH": python_path,
            "PYTHONHOME": py_home,
        }),
    ]

trusted_py_runtime = rule(
    implementation = _trusted_runtime_impl,
    attrs = {
        "py_deps": attr.label_list(
            providers = [PyInfo],
            doc = """Python dependencies, including custom py_library targets
                     and targets installed via pip.""",
        ),
    },
    toolchains = [
        "@rules_python//python:toolchain_type",
    ],
    doc = """A rule to collect python runfiles and environment variables needed
             to execute python code with external depenencies from C++. A
             target of this type can be provided to the `data` attribute of a
             cc_library rule to provide runfiles. A target of this type can be
             provided to the `toolchains` attribute of a cc_binary or cc_test
             rule to provide the TemplateVariableInfo that contains environment
             variables that should be set on the `env` attribute of the same
             cc_binary or cc_test rule.""",
)
