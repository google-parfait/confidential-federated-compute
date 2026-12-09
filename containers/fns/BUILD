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
load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")

package(
    default_visibility = ["//:__subpackages__"],
    features = ["layering_check"],
)

cc_library(
    name = "fns",
    srcs = [
        "batch_do_fn.cc",
        "confidential_transform_server.cc",
        "do_fn.cc",
        "fn.cc",
        "fn_utils.cc",
        "global_reduce_fn.cc",
        "map_fn.cc",
    ],
    hdrs = [
        "batch_do_fn.h",
        "confidential_transform_server.h",
        "do_fn.h",
        "fn.h",
        "fn_factory.h",
        "fn_utils.h",
        "global_reduce_fn.h",
        "map_fn.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//containers:confidential_transform_server_base",
        "//containers:session",
        "//containers/common:privacy_id_utils",
        "//containers/common/io:any_bundle",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_protobuf//:any_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:blob_header_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:confidential_transform_cc_proto",
        "@oak//cc/crypto:signing_key",
    ],
)

cc_test(
    name = "confidential_transform_server_test",
    srcs = ["confidential_transform_server_test.cc"],
    deps = [
        ":fns",
        "//containers:crypto_test_utils",
        "//containers:session",
        "//containers/fns/testing",
        "//testing:matchers",
        "//testing:parse_text_proto",
        "@com_github_grpc_grpc//:grpc++",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_protobuf//:any_cc_proto",
        "@federated_compute//fcp/base:status_converters",
        "@federated_compute//fcp/protos/confidentialcompute:confidential_transform_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:kms_cc_proto",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
        "@oak//cc/crypto:client_encryptor",
        "@oak//cc/crypto:encryption_key",
    ],
)

cc_test(
    name = "map_fn_test",
    srcs = ["map_fn_test.cc"],
    deps = [
        ":fns",
        "//containers/common/io:any_bundle",
        "//containers/testing",
        "//testing:parse_text_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:cord",
        "@com_google_protobuf//:any_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:tee_payload_metadata_cc_proto",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "do_fn_test",
    srcs = ["do_fn_test.cc"],
    deps = [
        ":fns",
        "//containers/common/io:any_bundle",
        "//containers/testing",
        "//testing:parse_text_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:cord",
        "@com_google_protobuf//:any_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:blob_header_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:confidential_transform_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:tee_payload_metadata_cc_proto",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "fn_utils_test",
    srcs = ["fn_utils_test.cc"],
    deps = [
        ":fns",
        "@com_google_absl//absl/strings:string_view",
        "@federated_compute//fcp/protos/confidentialcompute:blob_header_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:confidential_transform_cc_proto",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "fn_test",
    srcs = ["fn_test.cc"],
    deps = [
        ":fns",
        "//containers:session",
        "//containers/common/io:any_bundle",
        "//containers/fns/testing",
        "//containers/testing",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_protobuf//:any_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:blob_header_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:confidential_transform_cc_proto",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "batch_do_fn_test",
    srcs = ["batch_do_fn_test.cc"],
    deps = [
        ":fns",
        "//containers:session",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_protobuf//:any_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:blob_header_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:confidential_transform_cc_proto",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "global_reduce_fn_test",
    srcs = ["global_reduce_fn_test.cc"],
    deps = [
        ":fns",
        "//containers:session",
        "//containers/testing",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_protobuf//:any_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:blob_header_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:confidential_transform_cc_proto",
        "@federated_compute//fcp/protos/confidentialcompute:construct_user_session_cc_proto",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ],
)
