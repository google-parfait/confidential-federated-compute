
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

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "fcp/protos/confidentialcompute/private_inference.pb.h"
#include "pi_client.h"

namespace confidential_federated_compute::private_inference {

const int DEFAULT_HOST_PROXY_PORT_WHEN_UNSPECIFIED = 8000;

PiBatchedInferenceEngine::PiBatchedInferenceEngine(
    std::unique_ptr<PiClient> pi_client)
    : pi_client_(std::move(pi_client)) {}

std::vector<absl::StatusOr<std::string>>
PiBatchedInferenceEngine::DoBatchedInference(std::vector<std::string> prompts) {
  std::vector<inference::InferenceRequest> requests;
  requests.reserve(prompts.size());
  for (std::string& prompt : prompts) {
    requests.push_back({std::move(prompt), {}});
  }
  return DoBatchedInferenceWithMedia(std::move(requests));
}

std::vector<absl::StatusOr<std::string>>
PiBatchedInferenceEngine::DoBatchedInferenceWithMedia(
    std::vector<inference::InferenceRequest> requests) {
  std::vector<absl::StatusOr<std::string>> results;
  results.reserve(requests.size());

  absl::Status init_status = pi_client_->Initialize();
  if (!init_status.ok()) {
    LOG(ERROR) << "Failed to initialize PiClient before batch processing: "
               << init_status;
    for (size_t i = 0; i < requests.size(); ++i) {
      results.push_back(init_status);
    }
    return results;
  }

  for (const inference::InferenceRequest& request : requests) {
    results.push_back(pi_client_->Generate(request));
  }

  pi_client_->Cleanup();
  return results;
}

PiBatchedInferenceProvider::PiBatchedInferenceProvider(
    std::string server_address)
    : server_address_(std::move(server_address)) {}

absl::StatusOr<std::shared_ptr<
    ::confidential_federated_compute::inference::BatchedInferenceEngine>>
PiBatchedInferenceProvider::GetEngineForInferenceConfig(
    const fcp::confidentialcompute::InferenceInitializeConfiguration&
        init_config,
    const ::confidential_federated_compute::fns::WriteConfigurationMap&
        write_configuration_map) {
  // This backend proxies inference out to a host process, so it has no use for
  // the model weight blobs streamed during StreamInitialize.
  const fcp::confidentialcompute::InferenceConfiguration& config =
      init_config.inference_config();
  int port = DEFAULT_HOST_PROXY_PORT_WHEN_UNSPECIFIED;
  if (config.has_proxy_config() &&
      config.proxy_config().host_proxy_port() > 0) {
    port = config.proxy_config().host_proxy_port();
  }
  // The port number is taken from the InferenceConfiguration received from
  // the collaborator's server. This assumes server_address_ is just an IP
  // or hostname without a port.
  std::string server_target = absl::StrFormat("%s:%d", server_address_, port);
  if (!config.has_paic_config()) {
    return absl::InvalidArgumentError(
        "InferenceConfiguration is missing paic_config.");
  }
  absl::Status media_status = ValidateMediaConfig(config);
  if (!media_status.ok()) {
    return media_status;
  }
  int feature_name_id = config.paic_config().paic_feature_id();
  absl::StatusOr<std::unique_ptr<PiClient>> pi_client =
      CreatePiClient(server_target, feature_name_id, config.runtime_config());
  if (!pi_client.ok()) {
    LOG(ERROR) << "Failed to create PiClient: " << pi_client.status();
    return pi_client.status();
  }
  return std::make_shared<PiBatchedInferenceEngine>(
      std::move(pi_client.value()));
}

}  // namespace confidential_federated_compute::private_inference
