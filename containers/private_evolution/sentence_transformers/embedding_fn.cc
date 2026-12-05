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
#include "embedding_fn.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "archive_utils.h"
#include "containers/fns/do_fn.h"
#include "containers/fns/fn.h"
#include "containers/fns/fn_factory.h"
#include "containers/session.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "fcp/protos/confidentialcompute/sentence_transformers_config.pb.h"
#include "google/protobuf/any.pb.h"
#include "tensor_utils.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/federated_compute_checkpoint_builder.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/federated_compute_checkpoint_parser.h"

namespace confidential_federated_compute::sentence_transformers {
namespace {

using ::confidential_federated_compute::fns::DoFn;
using ::confidential_federated_compute::fns::Fn;
using ::confidential_federated_compute::fns::FnFactory;
using ::confidential_federated_compute::fns::WriteConfigurationMap;
using ::fcp::confidentialcompute::EncodeConfig;
using ::fcp::confidentialcompute::
    SentenceTransformersContainerInitializeConfiguration;
using ::google::protobuf::Any;
using ::tensorflow_federated::aggregation::DT_STRING;
using ::tensorflow_federated::aggregation::
    FederatedComputeCheckpointBuilderFactory;
using ::tensorflow_federated::aggregation::
    FederatedComputeCheckpointParserFactory;

// Implementation of DoFn interface that generates embeddings for input data.
// Not thread-safe.
class EmbeddingFn final : public DoFn {
 public:
  EmbeddingFn(absl::string_view model_artifact_path,
              std::optional<std::string> prompt,
              EncodeConfig::InputModality input_modality,
              std::unique_ptr<ModelDelegate> model_delegate);

  // Initialize embedding model, and initialize python runtime when needed.
  absl::Status InitializeReplica(google::protobuf::Any config,
                                 ConfigureContext& context) override;

  // Finalize python runtime when needed.
  absl::Status FinalizeReplica(Any config, FnContext& context) override;

  absl::Status Do(KV input, DoContext& context) override;

 private:
  // Generate embeddings for a given batch of inputs.
  // Input: a FederatedComputeCheckpoint with a string tensor, the name of the
  // tensor is kDataTensorName. For text, the values inside the tensor are utf-8
  // encoded strings. For audio, each value is the bytes of one 16 kHz audio
  // file. Output: a FederatedComputeCheckpoint with a 2D float tensor, the
  // name of the tensor is kDataTensorName. First dimension of the tensor is the
  // batch dimension. The second dimension is the embedding dimension.
  absl::StatusOr<std::string> Process(std::string unencrypted_data);

  std::string model_artifact_path_;
  std::optional<std::string> prompt_;
  EncodeConfig::InputModality input_modality_;
  std::unique_ptr<ModelDelegate> delegate_;
};

EmbeddingFn::EmbeddingFn(absl::string_view model_artifact_path,
                         std::optional<std::string> prompt,
                         EncodeConfig::InputModality input_modality,
                         std::unique_ptr<ModelDelegate> model_delegate) {
  model_artifact_path_ = std::string(model_artifact_path);
  prompt_ = prompt;
  input_modality_ = input_modality;
  delegate_ = std::move(model_delegate);
};

absl::Status EmbeddingFn::InitializeReplica(Any config,
                                            ConfigureContext& context) {
  if (!delegate_->InitializeModel(model_artifact_path_)) {
    LOG(WARNING) << "Model initialization failed.";
    return absl::InvalidArgumentError("Model initialization failed");
  }
  LOG(INFO) << "Replica initialized.";
  return absl::OkStatus();
}

absl::Status EmbeddingFn::FinalizeReplica(Any config, FnContext& context) {
  LOG(INFO) << "Replica finalized.";
  return absl::OkStatus();
}

absl::Status EmbeddingFn::Do(KV input, DoContext& context) {
  ABSL_ASSIGN_OR_RETURN(std::string output, Process(std::move(input.data)));

  if (!context.EmitEncrypted(
          /*reencryption_key_index=*/0,
          Session::KV(std::move(input.key), std::move(output),
                      std::move(input.blob_id)))) {
    return absl::InvalidArgumentError("Emit failed.");
  }
  return absl::OkStatus();
}

absl::StatusOr<std::string> EmbeddingFn::Process(std::string unencrypted_data) {
  FederatedComputeCheckpointParserFactory parser_factory;
  ABSL_ASSIGN_OR_RETURN(
      auto parser,
      parser_factory.Create(absl::Cord(std::move(unencrypted_data))));
  ABSL_ASSIGN_OR_RETURN(auto tensor,
                        parser->GetTensor(std::string(kDataTensorName)));
  if (tensor.dtype() != DT_STRING) {
    return absl::InvalidArgumentError("Unsupported tensor data type.");
  }
  LOG(INFO) << "Generating embedding";
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::vector<float>> embeddings,
      input_modality_ == EncodeConfig::AUDIO
          ? delegate_->GenerateAudioEmbeddings(tensor.ToStringVector())
          : delegate_->GenerateEmbeddings(tensor.ToStringVector(), prompt_));

  ABSL_ASSIGN_OR_RETURN(auto t, CreateEmbeddingTensor(std::move(embeddings)));
  FederatedComputeCheckpointBuilderFactory builder_factory;
  auto builder = builder_factory.Create();
  ABSL_RETURN_IF_ERROR(
      builder->Add(std::string(kDataTensorName), std::move(t)));
  ABSL_ASSIGN_OR_RETURN(absl::Cord ckpt_cord, builder->Build());

  return std::string(std::move(ckpt_cord));
}

class EmbeddingFnFactory
    : public confidential_federated_compute::fns::FnFactory {
 public:
  explicit EmbeddingFnFactory(absl::string_view model_artifacts_path,
                              std::optional<std::string> prompt,
                              EncodeConfig::InputModality input_modality,
                              ModelDelegateFactory& delegate_factory)
      : model_artifacts_path_(std::string(model_artifacts_path)),
        prompt_(prompt),
        input_modality_(input_modality),
        delegate_factory_(delegate_factory) {}

  absl::StatusOr<std::unique_ptr<fns::Fn>> CreateFn() const override {
    return std::make_unique<EmbeddingFn>(model_artifacts_path_, prompt_,
                                         input_modality_,
                                         delegate_factory_.Create());
  }

 private:
  std::string model_artifacts_path_;
  std::optional<std::string> prompt_;
  EncodeConfig::InputModality input_modality_;
  ModelDelegateFactory& delegate_factory_;
};

}  // namespace

EmbeddingFnFactoryProvider CreateEmbeddingFnFactoryProvider(
    ModelDelegateFactory& delegate_factory, absl::string_view tmp_dir) {
  return [&delegate_factory, tmp_dir](
             const Any& configuration, const Any& config_constraints,
             const WriteConfigurationMap& write_configuration_map)
             -> absl::StatusOr<std::unique_ptr<FnFactory>> {
    SentenceTransformersContainerInitializeConfiguration config;
    if (!configuration.UnpackTo(&config)) {
      return absl::InvalidArgumentError(
          "Configuration cannot be unpacked into "
          "SentenceTransformerContainerInitializeConfiguration");
    }
    EncodeConfig::InputModality input_modality =
        config.encode_config().input_modality();
    if (input_modality == EncodeConfig::INPUT_MODALITY_UNSPECIFIED) {
      input_modality = EncodeConfig::TEXT;
    }
    if (input_modality != EncodeConfig::TEXT &&
        input_modality != EncodeConfig::AUDIO) {
      return absl::InvalidArgumentError("Unsupported input modality.");
    }
    if (!write_configuration_map.contains(
            config.model_artifacts_configuration_id())) {
      return absl::InvalidArgumentError(
          "Model artifacts archive is not in the write configuration map.");
    }
    std::string archive_path =
        write_configuration_map.at(config.model_artifacts_configuration_id());
    ABSL_ASSIGN_OR_RETURN(std::string model_artifacts_path,
                          ExtractAll(archive_path, tmp_dir));
    LOG(WARNING) << "model archive path is " << model_artifacts_path;
    std::optional<std::string> prompt;
    if (config.has_encode_config() &&
        !config.encode_config().prompt().empty()) {
      if (input_modality == EncodeConfig::AUDIO) {
        LOG(WARNING)
            << "Ignoring prompt because prompts are not used for audio inputs.";
      } else {
        prompt = config.encode_config().prompt();
      }
    }
    return std::make_unique<EmbeddingFnFactory>(
        model_artifacts_path, prompt, input_modality, delegate_factory);
  };
}

}  // namespace confidential_federated_compute::sentence_transformers
