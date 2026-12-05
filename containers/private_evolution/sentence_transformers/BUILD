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

load("@bazel_toolchains//rules/exec_properties:exec_properties.bzl", "create_rbe_exec_properties_dict")
load("@confidential-federated-compute//containers/bazel:embedded_python_env.bzl", "embedded_python_env")
load("@oak//bazel:defs.bzl", "oci_runtime_bundle")
load("@pip//:requirements.bzl", "requirement")
load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library", "cc_test")
load("@rules_oci//oci:defs.bzl", "oci_image")
load("@rules_pkg//pkg:install.bzl", "pkg_install")
load("@rules_pkg//pkg:mappings.bzl", "pkg_files")
load("@rules_pkg//pkg:tar.bzl", "pkg_tar")
load("@rules_python//python:defs.bzl", "py_library")
load("@rules_python//python:pip.bzl", "compile_pip_requirements")

platform(
    name = "remote_platform",
    constraint_values = [
        "@platforms//os:linux",
        "@platforms//cpu:x86_64",
    ],
    exec_properties = create_rbe_exec_properties_dict(
        container_image = "docker://gcr.io/cloud-marketplace/google/debian12@sha256:be15f84c44c4ee68b4f187128f0278df1b0f424c04fb5f08b098967d5b896388",
        os_family = "Linux",
    ),
    parents = ["@local_config_platform//:host"],
)

# Define a set of PIP-provided deps to use.
compile_pip_requirements(
    name = "requirements",
    timeout = "long",
    extra_args = [
        "--allow-unsafe",
        "--resolver=backtracking",
        "--extra-index-url=https://download.pytorch.org/whl/cpu",
    ],
    requirements_in = "requirements.in",
    requirements_txt = "requirements_lock.txt",
)

py_library(
    name = "generate_embedding",
    srcs = ["generate_embedding.py"],
    deps = [
        # Needed by the processors of multimodal models (e.g. EmbeddingGemma 2).
        requirement("pillow"),
        requirement("sentence-transformers"),
        # Decodes audio inputs.
        requirement("soundfile"),
        requirement("torchvision"),
    ],
)

cc_library(
    name = "model_delegate",
    hdrs = ["model_delegate.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

# The Python environment of the container: the hermetic Python toolchain and
# the Python code it runs. Link it into every binary and test that runs Python.
embedded_python_env(
    name = "py_env",
    deps = [":generate_embedding"],
)

cc_library(
    name = "py_model_delegate",
    srcs = ["py_model_delegate.cc"],
    hdrs = ["py_model_delegate.h"],
    deps = [
        ":model_delegate",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@confidential-federated-compute//containers/python:embedded_python",
        "@pybind11",
    ],
)

cc_test(
    name = "py_model_delegate_test",
    size = "medium",
    srcs = ["py_model_delegate_test.cc"],
    env = {
        # The test creates its model locally. Make sure that nothing tries to
        # download one.
        "HF_HUB_OFFLINE": "1",
        # Run the model on the calling thread. ThreadSanitizer doesn't see how
        # the thread pools of OpenMP (used by torch) and of the tokenizers
        # library synchronize, and reports data races in them.
        "OMP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    },
    # LeakSanitizer reports the objects that CPython, pybind11 and the Python
    # packages' native code never free.
    tags = ["noasan"],
    deps = [
        ":py_env",
        ":py_model_delegate",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
        "@pybind11",
    ],
)

cc_library(
    name = "archive_utils",
    srcs = ["archive_utils.cc"],
    hdrs = ["archive_utils.h"],
    deps = [
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@federated_compute//fcp/base",
        "@libarchive//libarchive:archive",
    ],
)

cc_test(
    name = "archive_utils_test",
    srcs = ["archive_utils_test.cc"],
    data = ["//test:archive_utils_test_resource"],
    deps = [
        ":archive_utils",
        "@bazel_tools//tools/cpp/runfiles",
        "@com_google_absl//absl/status:status_matchers",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ],
)

cc_library(
    name = "embedding_fn",
    srcs = ["embedding_fn.cc"],
    hdrs = ["embedding_fn.h"],
    deps = [
        ":archive_utils",
        ":model_delegate",
        ":tensor_utils",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_protobuf//:any_cc_proto",
        "@confidential-federated-compute//containers:session",
        "@confidential-federated-compute//containers/fns:fns",
        "@federated_compute//fcp/protos/confidentialcompute:confidential_transform_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:sentence_transformers_config_cc_proto",
        "@org_tensorflow_federated//tensorflow_federated/cc/core/impl/aggregation/protocol:federated_compute_checkpoint_builder",
        "@org_tensorflow_federated//tensorflow_federated/cc/core/impl/aggregation/protocol:federated_compute_checkpoint_parser",
    ],
)

cc_test(
    name = "embedding_fn_test",
    srcs = ["embedding_fn_test.cc"],
    data = ["//test:archive_utils_test_resource"],
    deps = [
        ":embedding_fn",
        ":tensor_utils",
        "@bazel_tools//tools/cpp/runfiles",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_protobuf//:any_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:blob_header_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:confidential_transform_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:sentence_transformers_config_cc_proto",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ],
)

cc_library(
    name = "tensor_utils",
    srcs = ["tensor_utils.cc"],
    hdrs = ["tensor_utils.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@org_tensorflow_federated//tensorflow_federated/cc/core/impl/aggregation/core:tensor",
    ],
)

cc_test(
    name = "tensor_utils_test",
    srcs = ["tensor_utils_test.cc"],
    deps = [
        ":tensor_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ],
)

cc_binary(
    name = "main",
    srcs = ["main.cc"],
    deps = [
        ":embedding_fn",
        ":py_env",
        ":py_model_delegate",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@confidential-federated-compute//containers/fns:fns",
        "@oak//cc/containers/sdk:encryption_key_handle",
        "@oak//cc/containers/sdk:orchestrator_client",
        "@oak//cc/containers/sdk:signing_key_handle",
    ],
)

pkg_tar(
    name = "tar",
    srcs = [":main"],
    include_runfiles = True,
)

oci_image(
    name = "oci_image",
    base = "@distroless_cc_debian12_base",
    entrypoint = ["/main"],
    tars = [
        # Debian packages that the distroless base image doesn't have, such as
        # zlib. See MODULE.bazel.
        "@bookworm//:flat",
        ":tar",
    ],
)

oci_runtime_bundle(
    name = "oci_runtime_bundle",
    image = ":oci_image",
    visibility = ["//:__pkg__"],
)

# All release (i.e. production) binaries, along with their names in the
# destination directory.
_RELEASE_BINARIES = {
    # keep-sorted start
    "//:oci_runtime_bundle.tar": "sentence_transformers/container.tar",
    # keep-sorted end
}

pkg_files(
    name = "release_binaries",
    srcs = _RELEASE_BINARIES.keys(),
    renames = _RELEASE_BINARIES,
)

pkg_install(
    name = "install_release_binaries",
    srcs = [":release_binaries"],
)

# All release and testing binaries, along with their names in the destination
# directory.
_ALL_BINARIES = _RELEASE_BINARIES | {
    # keep-sorted start
    # keep-sorted end
}

pkg_files(
    name = "all_binaries",
    srcs = _ALL_BINARIES.keys(),
    renames = _ALL_BINARIES,
)

pkg_install(
    name = "install_all_binaries",
    srcs = [":all_binaries"],
)
