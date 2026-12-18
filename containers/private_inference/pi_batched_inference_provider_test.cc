// Copyright 2025 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "pi_batched_inference_provider.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "containers/common/inference/batched_inference_engine.h"
#include "fcp/protos/confidentialcompute/private_inference.pb.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "pi_client.h"

namespace confidential_federated_compute::private_inference {
namespace {

using ::fcp::confidentialcompute::InferenceConfiguration;
using ::fcp::confidentialcompute::InferenceInitializeConfiguration;

TEST(PiBatchedInferenceProviderTest, GetEngineFailsWhenPaicConfigMissing) {
  PiBatchedInferenceProvider provider("localhost:12345");
  InferenceInitializeConfiguration init_config;
  // Test with no paic_config, which should fail validation.
  auto engine = provider.GetEngineForInferenceConfig(init_config, {});
  EXPECT_EQ(engine.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(PiBatchedInferenceProviderTest,
     DoBatchedInferenceFailsWhenServerUnreachable) {
  PiBatchedInferenceProvider provider("localhost:12345");
  InferenceInitializeConfiguration init_config;
  init_config.mutable_inference_config()
      ->mutable_paic_config()
      ->set_paic_feature_id(100);
  auto engine = provider.GetEngineForInferenceConfig(init_config, {});

  // The engine shouldn't be nullptr, it handles creation unconditionally since
  // handshake happens in DoBatchedInference.
  ASSERT_TRUE(engine.ok()) << engine.status();
  ASSERT_NE(*engine, nullptr);

  auto results = (*engine)->DoBatchedInference({"test_prompt"});
  ASSERT_EQ(results.size(), 1);
  EXPECT_FALSE(results[0].ok());
}

// Returns a config whose task has a media column of the given MIME type.
InferenceInitializeConfiguration GetMediaInitConfig(
    const std::string& mime_type) {
  InferenceInitializeConfiguration init_config;
  auto* inference_config = init_config.mutable_inference_config();
  inference_config->mutable_paic_config()->set_paic_feature_id(100);
  auto* task = inference_config->add_inference_task();
  task->mutable_prompt()->set_prompt_template("Transcribe.");
  auto* media_column = task->mutable_column_config()->add_media_columns();
  media_column->set_name("audio");
  media_column->set_mime_type(mime_type);
  return init_config;
}

TEST(PiBatchedInferenceProviderTest, GetEngineSucceedsWithOggAudioColumn) {
  PiBatchedInferenceProvider provider("localhost:12345");
  auto engine =
      provider.GetEngineForInferenceConfig(GetMediaInitConfig("audio/ogg"), {});
  ASSERT_TRUE(engine.ok()) << engine.status();
  ASSERT_NE(*engine, nullptr);
  EXPECT_TRUE((*engine)->SupportsMedia());
}

TEST(PiBatchedInferenceProviderTest, GetEngineFailsWithUnsupportedMimeType) {
  PiBatchedInferenceProvider provider("localhost:12345");
  auto engine =
      provider.GetEngineForInferenceConfig(GetMediaInitConfig("audio/oog"), {});
  EXPECT_EQ(engine.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(engine.status().message(),
              testing::HasSubstr("Unsupported MIME type audio/oog"));
}

TEST(PiBatchedInferenceProviderTest, GetEngineFailsWithInvalidMediaConfig) {
  // Pairs of a change to a valid config and the error it's rejected with.
  using ConfigEdit = void (*)(InferenceConfiguration*);
  const std::vector<std::pair<ConfigEdit, std::string>> test_cases = {
      {[](InferenceConfiguration* config) {
         config->mutable_inference_task(0)
             ->mutable_column_config()
             ->mutable_media_columns(0)
             ->clear_name();
       },
       "must have a name and a MIME type"},
      {[](InferenceConfiguration* config) {
         config->mutable_inference_task(0)
             ->mutable_column_config()
             ->mutable_media_columns(0)
             ->clear_mime_type();
       },
       "must have a name and a MIME type"},
      {[](InferenceConfiguration* config) {
         config->mutable_inference_task(0)
             ->mutable_column_config()
             ->add_input_column_names("audio");
       },
       "both an input column and a media column"},
      {[](InferenceConfiguration* config) {
         config->mutable_inference_task(0)
             ->mutable_prompt()
             ->set_prompt_template("Transcribe {audio}.");
       },
       "placeholder for media column audio"},
      {[](InferenceConfiguration* config) {
         config->mutable_inference_task(0)
             ->mutable_prompt()
             ->clear_prompt_template();
       },
       "must have a prompt template"},
      {[](InferenceConfiguration* config) {
         config->mutable_runtime_config()->set_max_media_size_bytes(0);
       },
       "max_media_size_bytes must be positive"},
  };
  PiBatchedInferenceProvider provider("localhost:12345");
  for (const auto& [edit, error] : test_cases) {
    SCOPED_TRACE(error);
    InferenceInitializeConfiguration init_config =
        GetMediaInitConfig("audio/ogg");
    edit(init_config.mutable_inference_config());

    auto engine = provider.GetEngineForInferenceConfig(init_config, {});

    EXPECT_EQ(engine.status().code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(engine.status().message(), testing::HasSubstr(error));
  }
}

// A PiClient that records the prompts of the requests it gets.
class FakePiClient : public PiClient {
 public:
  explicit FakePiClient(std::vector<std::string>* prompts)
      : prompts_(prompts) {}

  absl::StatusOr<std::string> Generate(
      const inference::InferenceRequest& request) override {
    prompts_->push_back(request.prompt);
    return "reply to " + request.prompt;
  }
  absl::Status Initialize() override { return absl::OkStatus(); }
  void Cleanup() override {}

 private:
  std::vector<std::string>* prompts_;
};

TEST(PiBatchedInferenceEngineTest,
     DoBatchedInferenceWithMediaForwardsRequests) {
  std::vector<std::string> prompts;
  PiBatchedInferenceEngine engine(std::make_unique<FakePiClient>(&prompts));

  auto results = engine.DoBatchedInferenceWithMedia({
      {"first", {{"audio/ogg", "abc"}}},
      {"second", {{"audio/ogg", "def"}}},
  });

  ASSERT_EQ(results.size(), 2);
  ASSERT_TRUE(results[0].ok()) << results[0].status();
  EXPECT_EQ(*results[0], "reply to first");
  ASSERT_TRUE(results[1].ok()) << results[1].status();
  EXPECT_EQ(*results[1], "reply to second");
  EXPECT_THAT(prompts, testing::ElementsAre("first", "second"));
}

TEST(PiBatchedInferenceProviderTest, GetEngineSucceedsWithRuntimeConfig) {
  PiBatchedInferenceProvider provider("localhost:12345");
  InferenceInitializeConfiguration init_config;
  init_config.mutable_inference_config()
      ->mutable_paic_config()
      ->set_paic_feature_id(100);
  init_config.mutable_inference_config()
      ->mutable_runtime_config()
      ->set_max_generated_tokens(128);
  init_config.mutable_inference_config()
      ->mutable_runtime_config()
      ->set_temperature_diff(-0.3);
  init_config.mutable_inference_config()
      ->mutable_runtime_config()
      ->set_thinking_budget(512);
  auto engine = provider.GetEngineForInferenceConfig(init_config, {});
  ASSERT_TRUE(engine.ok()) << engine.status();
  EXPECT_NE(*engine, nullptr);
}

}  // namespace
}  // namespace confidential_federated_compute::private_inference
