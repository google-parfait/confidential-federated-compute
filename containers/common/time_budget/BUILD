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

load("@com_google_protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")
load("@com_google_protobuf//bazel:proto_library.bzl", "proto_library")
load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")

package(default_visibility = ["//containers:__subpackages__"])

proto_library(
    name = "budget_proto",
    srcs = ["budget.proto"],
    visibility = ["//visibility:public"],
)

cc_proto_library(
    name = "budget_cc_proto",
    visibility = ["//visibility:public"],
    deps = [":budget_proto"],
)

cc_library(
    name = "budget_interval_map",
    srcs = ["budget_interval_map.cc"],
    hdrs = ["budget_interval_map.h"],
    visibility = ["//visibility:public"],
    deps = [
        "//containers/common/intervals:interval",
        "//containers/common/intervals:interval_map",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
    ],
)

cc_test(
    name = "budget_interval_map_test",
    size = "small",
    srcs = ["budget_interval_map_test.cc"],
    deps = [
        ":budget_interval_map",
        "//containers/common/intervals:interval",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ],
)

cc_library(
    name = "time_budget",
    srcs = ["time_budget.cc"],
    hdrs = ["time_budget.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":budget_cc_proto",
        ":budget_interval_map",
        "//containers/common/intervals:interval",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
    ],
)

cc_test(
    name = "time_budget_test",
    srcs = ["time_budget_test.cc"],
    deps = [
        ":budget_cc_proto",
        ":time_budget",
        "//containers/common/intervals:interval",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@googletest//:gtest",
        "@googletest//:gtest_main",
    ],
)
