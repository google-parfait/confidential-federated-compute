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

#ifndef CONFIDENTIAL_FEDERATED_COMPUTE_CONTAINERS_COMMON_INFERENCE_BATCHED_INFERENCE_ENGINE_H_
#define CONFIDENTIAL_FEDERATED_COMPUTE_CONTAINERS_COMMON_INFERENCE_BATCHED_INFERENCE_ENGINE_H_

#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "containers/fns/fn_factory.h"
#include "fcp/protos/confidentialcompute/private_inference.pb.h"

namespace confidential_federated_compute::inference {

// A media input of an inference request, sent to the model as inline data.
struct MediaPart {
  // The IANA MIME type of `data`, e.g. "audio/ogg".
  std::string mime_type;
  // The bytes of one media file.
  std::string data;
};

// The input of one inference call that has media.
struct InferenceRequest {
  std::string prompt;
  // One part per ColumnConfiguration.media_columns entry, in that order.
  std::vector<MediaPart> media_parts;
};

class BatchedInferenceEngine {
 public:
  virtual ~BatchedInferenceEngine() {}

  virtual std::vector<absl::StatusOr<std::string>> DoBatchedInference(
      std::vector<std::string> prompts) = 0;

  // Returns whether the engine implements DoBatchedInferenceWithMedia.
  // Configurations with media columns are rejected for engines that don't.
  virtual bool SupportsMedia() const { return false; }

  // Used in place of DoBatchedInference for configurations with media columns.
  // Returns one result per request, in the order of `requests`.
  virtual std::vector<absl::StatusOr<std::string>> DoBatchedInferenceWithMedia(
      std::vector<InferenceRequest> requests) {
    return std::vector<absl::StatusOr<std::string>>(
        requests.size(),
        absl::InternalError("The engine doesn't support media."));
  }
};

class BatchedInferenceEngineProvider {
 public:
  virtual ~BatchedInferenceEngineProvider() {}

  // Returns the engine to use for the given initialization configuration.
  //
  // `write_configuration_map` maps configuration ids to the on-disk paths of
  // the blobs streamed during StreamInitialize, which is how backends that
  // load model weights in-process find them.
  virtual absl::StatusOr<std::shared_ptr<BatchedInferenceEngine>>
  GetEngineForInferenceConfig(
      const fcp::confidentialcompute::InferenceInitializeConfiguration&
          init_config,
      const fns::WriteConfigurationMap& write_configuration_map) = 0;
};

}  // namespace confidential_federated_compute::inference

#endif  // CONFIDENTIAL_FEDERATED_COMPUTE_CONTAINERS_COMMON_INFERENCE_BATCHED_INFERENCE_ENGINE_H_
