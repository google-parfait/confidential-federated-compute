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

#ifndef CONFIDENTIAL_FEDERATED_COMPUTE_CONTAINERS_PRIVATE_INFERENCE_PI_CLIENT_H_
#define CONFIDENTIAL_FEDERATED_COMPUTE_CONTAINERS_PRIVATE_INFERENCE_PI_CLIENT_H_

#include <memory>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "containers/common/inference/batched_inference_engine.h"
#include "fcp/protos/confidentialcompute/private_inference.pb.h"
#include "src/com/google/android/as/oss/privateinference/api/private_aratea_service.pb.h"
#include "src/com/google/android/as/oss/privateinference/service/api/private_inference.pb.h"

namespace confidential_federated_compute::private_inference {

// Validates media column and runtime settings in `config`.
absl::Status ValidateMediaConfig(
    const fcp::confidentialcompute::InferenceConfiguration& config);

class PiClient {
 public:
  virtual ~PiClient() = default;

  // Generates a response from the model server for the given request.
  // If the server response contains no text (e.g., due to safety filters or
  // empty candidates), returns an empty string.
  virtual absl::StatusOr<std::string> Generate(
      const inference::InferenceRequest& request) = 0;

  // Initializes the secure connection and session to the model server.
  virtual absl::Status Initialize() = 0;

  // Cleans up resources, gRPC streams, and sessions.
  virtual void Cleanup() = 0;
};

// TODO: This raw string client will be replaced by the private aratea feature
// later.
//
// `runtime_config.max_generated_tokens`, `runtime_config.temperature_diff`, and
// `runtime_config.thinking_budget` are forwarded to the PI server as the
// request's generation config, and `runtime_config.max_media_size_bytes` bounds
// per-request media parts; all other RuntimeConfig fields are ignored.
absl::StatusOr<std::unique_ptr<PiClient>> CreatePiClient(
    std::string server_address, int feature_name_id,
    const fcp::confidentialcompute::RuntimeConfig& runtime_config =
        fcp::confidentialcompute::RuntimeConfig());

namespace internal {

// Checks per-request media invariants (non-empty and within
// `max_media_size_bytes`, defaulting to 1 MiB when unset). Exposed for testing.
absl::Status ValidateMediaRequest(
    const inference::InferenceRequest& request,
    const fcp::confidentialcompute::RuntimeConfig& runtime_config);

// Maps a non-OK server stream close status into an absl::Status. Exposed for
// testing.
absl::Status MapStreamError(absl::StatusCode code, absl::string_view message,
                            bool has_media);

// Builds a PcsPrivateArateaRequest for the given feature ID, request, and
// runtime configuration. The request's media parts come before its prompt.
// Exposed for testing.
mdi::privatearatea::PcsPrivateArateaRequest BuildPrivateArateaRequest(
    int feature_name_id, const inference::InferenceRequest& request,
    const fcp::confidentialcompute::RuntimeConfig& runtime_config);

}  // namespace internal

}  // namespace confidential_federated_compute::private_inference

#endif  // CONFIDENTIAL_FEDERATED_COMPUTE_CONTAINERS_PRIVATE_INFERENCE_PI_CLIENT_H_
