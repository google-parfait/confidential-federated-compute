// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "gvisor_do_fn.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "containers/common/io/any_bundle.h"
#include "containers/fns/fn.h"
#include "containers/session.h"
#include "containers/testing/mocks.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "fcp/protos/confidentialcompute/construct_user_session.pb.h"
#include "fcp/protos/confidentialcompute/gvisor_config.pb.h"
#include "gmock/gmock.h"
#include "google/protobuf/any.pb.h"
#include "gtest/gtest.h"
#include "tensorflow_federated/cc/core/impl/aggregation/core/tensor.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/checkpoint_builder.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/checkpoint_parser.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/federated_compute_checkpoint_builder.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/federated_compute_checkpoint_parser.h"

namespace confidential_federated_compute::gvisor {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::fcp::confidentialcompute::GvisorContainerInitializeConfiguration;
using ::fcp::confidentialcompute::GvisorUnitInput;
using ::fcp::confidentialcompute::GvisorUnitOutput;
using ::fcp::confidentialcompute::PrivacyIdMetadata;
using ::fcp::confidentialcompute::ProtectedMetadata;
using ::fcp::confidentialcompute::WriteRequest;
using ::tensorflow_federated::aggregation::CheckpointBuilder;
using ::tensorflow_federated::aggregation::CheckpointParser;
using ::tensorflow_federated::aggregation::
    FederatedComputeCheckpointBuilderFactory;
using ::tensorflow_federated::aggregation::
    FederatedComputeCheckpointParserFactory;
using ::tensorflow_federated::aggregation::Tensor;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::NiceMock;
using ::testing::Pair;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;

// Answers every run with `stdout_data` and records how it was called.
struct FakeRunner : public ProgramRunner {
  std::optional<std::string> Run(absl::string_view input,
                                 absl::Duration timeout,
                                 size_t max_output_bytes) override {
    inputs.emplace_back(input);
    last_timeout = timeout;
    last_max_output_bytes = max_output_bytes;
    return stdout_data;
  }

  std::optional<std::string> stdout_data;
  std::vector<std::string> inputs;
  absl::Duration last_timeout;
  size_t last_max_output_bytes = 0;
};

std::string Checkpoint(std::vector<std::string> records) {
  std::unique_ptr<CheckpointBuilder> builder =
      FederatedComputeCheckpointBuilderFactory().Create();
  EXPECT_THAT(builder->Add("data", Tensor(std::move(records))), IsOk());
  absl::StatusOr<absl::Cord> checkpoint = builder->Build();
  EXPECT_THAT(checkpoint, IsOk());
  return std::string(*checkpoint);
}

std::string UnitInput(const std::vector<std::string>& records) {
  GvisorUnitInput input;
  for (const std::string& record : records) input.add_records(record);
  return input.SerializeAsString();
}

std::string UnitOutput(const std::vector<std::string>& outputs) {
  GvisorUnitOutput output;
  for (const std::string& value : outputs) output.add_outputs(value);
  return output.SerializeAsString();
}

ProtectedMetadata PrivacyUnitMetadata() {
  PrivacyIdMetadata privacy_id;
  privacy_id.set_privacy_id("user-1");
  ProtectedMetadata metadata;
  metadata.add_metadata()->PackFrom(privacy_id);
  return metadata;
}

// The outputs in a blob that the DoFn emitted, after the protected metadata
// that it bundled with them.
std::vector<std::string> Outputs(const Session::KV& blob) {
  absl::Cord data(blob.data);
  ProtectedMetadata metadata;
  EXPECT_TRUE(UnbundleAny(metadata, data));
  absl::StatusOr<std::unique_ptr<CheckpointParser>> parser =
      FederatedComputeCheckpointParserFactory().Create(data);
  EXPECT_THAT(parser, IsOk());
  absl::StatusOr<Tensor> outputs = (*parser)->GetTensor("data");
  EXPECT_THAT(outputs, IsOk());
  return outputs->ToStringVector();
}

class GvisorDoFnTest : public ::testing::Test {
 protected:
  GvisorDoFnTest() {
    ON_CALL(context_, EmitEncrypted(0, _))
        .WillByDefault([this](int, Session::KV blob) {
          emitted_.push_back(std::move(blob));
          return true;
        });
  }

  // Writes one input with `records` to a new DoFn with `config`.
  absl::Status Write(std::vector<std::string> records,
                     ProtectedMetadata metadata = PrivacyUnitMetadata(),
                     GvisorContainerInitializeConfiguration config = {}) {
    absl::StatusOr<std::unique_ptr<fns::Fn>> fn =
        CreateGvisorDoFnFactory(runner_, config)->CreateFn();
    EXPECT_THAT(fn, IsOk());
    WriteRequest request;
    request.mutable_first_request_metadata()
        ->mutable_unencrypted()
        ->set_blob_id("blob-1");
    return (*fn)
        ->Write(std::move(request), Checkpoint(std::move(records)),
                std::move(metadata), context_)
        .status();
  }

  std::shared_ptr<FakeRunner> runner_ = std::make_shared<FakeRunner>();
  NiceMock<MockContext> context_;
  std::vector<Session::KV> emitted_;
};

TEST_F(GvisorDoFnTest, RunsProgramOnceOnAllRecordsOfTheUnit) {
  runner_->stdout_data = UnitOutput({"es", "en"});

  ASSERT_THAT(Write({"hola", "hi", "ciao"}), IsOk());

  EXPECT_THAT(runner_->inputs, ElementsAre(UnitInput({"hola", "hi", "ciao"})));
  ASSERT_THAT(emitted_, SizeIs(1));
  EXPECT_EQ(emitted_[0].blob_id, "blob-1");
  EXPECT_THAT(Outputs(emitted_[0]), ElementsAre("es", "en"));
  EXPECT_THAT(context_.counters_,
              UnorderedElementsAre(Pair("gvisor-unit-ok", 1)));
}

TEST_F(GvisorDoFnTest, CountsRunWithoutOutputsAsOk) {
  runner_->stdout_data = UnitOutput({});

  ASSERT_THAT(Write({"hola"}), IsOk());

  ASSERT_THAT(emitted_, SizeIs(1));
  EXPECT_THAT(Outputs(emitted_[0]), IsEmpty());
  EXPECT_THAT(context_.counters_,
              UnorderedElementsAre(Pair("gvisor-unit-ok", 1)));
}

TEST_F(GvisorDoFnTest, FailsInputWithoutPrivacyIdMetadata) {
  runner_->stdout_data = UnitOutput({"es"});

  EXPECT_THAT(Write({"hola"}, ProtectedMetadata()),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  EXPECT_THAT(runner_->inputs, IsEmpty());
  EXPECT_THAT(emitted_, IsEmpty());
}

TEST_F(GvisorDoFnTest, EmitsNoOutputsIfProgramFails) {
  runner_->stdout_data = std::nullopt;

  ASSERT_THAT(Write({"hola", "hi"}), IsOk());

  ASSERT_THAT(emitted_, SizeIs(1));
  EXPECT_THAT(Outputs(emitted_[0]), IsEmpty());
  EXPECT_THAT(context_.counters_,
              UnorderedElementsAre(Pair("gvisor-unit-failed", 1)));
}

TEST_F(GvisorDoFnTest, EmitsNoOutputsIfProgramWritesSomethingElse) {
  // A 5-byte output with only 2 bytes left.
  runner_->stdout_data = std::string{'\x0a', '\x05', 'a', 'b'};

  ASSERT_THAT(Write({"hola"}), IsOk());

  ASSERT_THAT(emitted_, SizeIs(1));
  EXPECT_THAT(Outputs(emitted_[0]), IsEmpty());
  EXPECT_THAT(context_.counters_,
              UnorderedElementsAre(Pair("gvisor-unit-failed", 1)));
}

TEST_F(GvisorDoFnTest, EmitsNoOutputsIfProgramEmitsTooMany) {
  runner_->stdout_data = UnitOutput({"a", "b", "c"});
  GvisorContainerInitializeConfiguration config;
  config.set_max_outputs(2);

  ASSERT_THAT(Write({"hola"}, PrivacyUnitMetadata(), config), IsOk());

  ASSERT_THAT(emitted_, SizeIs(1));
  EXPECT_THAT(Outputs(emitted_[0]), IsEmpty());
  EXPECT_THAT(context_.counters_,
              UnorderedElementsAre(Pair("gvisor-unit-failed", 1)));
}

TEST_F(GvisorDoFnTest, AcceptsMaxOutputsAboveIntMax) {
  runner_->stdout_data = UnitOutput({"a", "b", "c"});
  GvisorContainerInitializeConfiguration config;
  config.set_max_outputs(std::numeric_limits<uint32_t>::max());

  ASSERT_THAT(Write({"hola"}, PrivacyUnitMetadata(), config), IsOk());

  ASSERT_THAT(emitted_, SizeIs(1));
  EXPECT_THAT(Outputs(emitted_[0]), ElementsAre("a", "b", "c"));
  EXPECT_THAT(context_.counters_,
              UnorderedElementsAre(Pair("gvisor-unit-ok", 1)));
}

TEST_F(GvisorDoFnTest, SkipsUnitOverInputLimit) {
  runner_->stdout_data = UnitOutput({"es"});
  GvisorContainerInitializeConfiguration config;
  config.set_max_input_bytes(UnitInput({"hola", "hi"}).size() - 1);

  ASSERT_THAT(Write({"hola", "hi"}, PrivacyUnitMetadata(), config), IsOk());

  EXPECT_THAT(runner_->inputs, IsEmpty());
  ASSERT_THAT(emitted_, SizeIs(1));
  EXPECT_THAT(Outputs(emitted_[0]), IsEmpty());
  EXPECT_THAT(context_.counters_,
              UnorderedElementsAre(Pair("gvisor-unit-failed", 1)));
}

TEST_F(GvisorDoFnTest, RunsUnitAtInputLimit) {
  runner_->stdout_data = UnitOutput({"es"});
  GvisorContainerInitializeConfiguration config;
  config.set_max_input_bytes(UnitInput({"hola", "hi"}).size());

  ASSERT_THAT(Write({"hola", "hi"}, PrivacyUnitMetadata(), config), IsOk());

  ASSERT_THAT(emitted_, SizeIs(1));
  EXPECT_THAT(Outputs(emitted_[0]), ElementsAre("es"));
}

TEST_F(GvisorDoFnTest, UsesDefaultLimits) {
  ASSERT_THAT(Write({"hola"}), IsOk());

  EXPECT_EQ(runner_->last_timeout, absl::Minutes(10));
  EXPECT_EQ(runner_->last_max_output_bytes, size_t{16} << 20);
}

TEST_F(GvisorDoFnTest, UsesConfiguredLimits) {
  GvisorContainerInitializeConfiguration config;
  config.set_unit_timeout_seconds(90);
  config.set_max_output_bytes(1024);

  ASSERT_THAT(Write({"hola"}, PrivacyUnitMetadata(), config), IsOk());

  EXPECT_EQ(runner_->last_timeout, absl::Seconds(90));
  EXPECT_EQ(runner_->last_max_output_bytes, size_t{1024});
}

TEST(ProvideGvisorDoFnFactoryTest, RejectsOtherConfiguration) {
  google::protobuf::Any configuration;
  configuration.PackFrom(PrivacyIdMetadata());
  EXPECT_THAT(ProvideGvisorDoFnFactory(configuration, google::protobuf::Any(),
                                       fns::WriteConfigurationMap()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ProvideGvisorDoFnFactoryTest, RequiresRootfsLayer) {
  google::protobuf::Any configuration;
  configuration.PackFrom(GvisorContainerInitializeConfiguration());
  EXPECT_THAT(ProvideGvisorDoFnFactory(configuration, google::protobuf::Any(),
                                       fns::WriteConfigurationMap()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace confidential_federated_compute::gvisor
