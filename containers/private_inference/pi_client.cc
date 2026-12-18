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

#include "pi_client.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "cc/oak_session/client_session.h"
#include "cc/oak_session/config.h"
#include "cc/oak_session/server_session.h"
#include "grpcpp/grpcpp.h"
#include "grpcpp/security/credentials.h"
#include "oak_session_utils.h"
#include "proto/services/session_v1_service.grpc.pb.h"
#include "src/com/google/android/as/oss/privateinference/api/private_aratea_service.pb.h"
#include "src/com/google/android/as/oss/privateinference/library/oakutil/public_keys.pb.h"
#include "src/com/google/android/as/oss/privateinference/service/api/private_inference.pb.h"

// Forward declaration of the Rust function.
extern "C" {
::oak::session::bindings::SessionConfigBuilder*
update_peer_unidirectional_session_config(
    ::oak::session::bindings::SessionConfigBuilder* builder,
    const char* tink_serialized_public_keyset_data,
    int tink_serialized_public_keyset_len);
}

constexpr absl::string_view kProdVerificationKeysPath =
    "private_inference/public_keys_prod_proto.binarypb";

namespace confidential_federated_compute::private_inference {

namespace {

using ::com::google::android::as::oss::privateinference::library::oakutil::
    VerificationKeys;
using ::com::google::android::as::oss::privateinference::service::api::
    PcsPrivateInferenceFeatureName;
using ::fcp::confidentialcompute::InferenceConfiguration;
using ::fcp::confidentialcompute::RuntimeConfig;
using ::mdi::privatearatea::PcsBlob;
using ::mdi::privatearatea::PcsContent;
using ::mdi::privatearatea::PcsGenerateContentRequest;
using ::mdi::privatearatea::PcsPrivateArateaRequest;
using ::mdi::privatearatea::PcsPrivateArateaResponse;
using ::oak::session::ClientSession;
using ::oak::session::v1::SessionRequest;
using ::oak::session::v1::SessionResponse;

// Base model temperature that `RuntimeConfig.temperature_diff` is applied to.
constexpr float kDefaultTemperature = 1.0f;

// The max size of a media value to use when RuntimeConfig.max_media_size_bytes
// is unset.
constexpr size_t kDefaultMaxMediaSizeBytes = 1 << 20;

// Only MIME types known to work are accepted, so that a wrong type fails at
// initialization.
bool IsSupportedMediaMimeType(absl::string_view mime_type) {
  return mime_type == "audio/ogg";
}

class PiClientImpl : public PiClient {
 public:
  explicit PiClientImpl(std::string server_address,
                        PcsPrivateInferenceFeatureName feature_name,
                        RuntimeConfig runtime_config)
      : server_address_(std::move(server_address)),
        feature_name_(feature_name),
        runtime_config_(std::move(runtime_config)) {}

  absl::Status Initialize() {
    // 1. Establish channel
    if (!channel_) {
      LOG(INFO) << "Creating channel to PI server: " << server_address_;
      channel_ = grpc::CreateChannel(server_address_,
                                     grpc::InsecureChannelCredentials());
      stub_ = oak::services::OakSessionV1Service::NewStub(channel_);
    }

    stream_.reset();
    session_.reset();
    context_ = std::make_unique<grpc::ClientContext>();
    stream_ = stub_->Stream(context_.get());

    // 2. Configure session (Attestation)
    VerificationKeys verification_keys;
    std::ifstream input(std::string(kProdVerificationKeysPath),
                        std::ios::binary);
    if (!input) {
      return absl::InternalError(absl::StrCat(
          "PiClientImpl::Initialize: Failed to open verification keys file: ",
          kProdVerificationKeysPath));
    }
    if (!verification_keys.ParseFromIstream(&input)) {
      return absl::InternalError(
          "PiClientImpl::Initialize: Failed to parse verification keys.");
    }
    auto builder = ::oak::session::SessionConfigBuilder(
        oak::session::AttestationType::kPeerUnidirectional,
        oak::session::HandshakeType::kNoiseNN);

    auto status = builder.UpdateRaw(
        [keys = verification_keys.tink_serialized_public_keyset()](
            ::oak::session::SessionConfigBuilderHolder raw_builder) {
          auto new_builder = update_peer_unidirectional_session_config(
              raw_builder.release(), keys.data(), keys.length());
          return ::oak::session::SessionConfigBuilderHolder(new_builder);
        });

    if (!status.ok()) {
      return absl::Status(
          status.code(),
          absl::StrCat(
              "PiClientImpl::Initialize: Failed to build session config: ",
              status.message()));
    }
    LOG(INFO) << "Session config built.";
    auto session_config = builder.Build();
    auto session_or = ::oak::session::ClientSession::Create(session_config);
    if (!session_or.ok()) {
      return absl::Status(
          session_or.status().code(),
          absl::StrCat(
              "PiClientImpl::Initialize: ClientSession::Create failed: ",
              session_or.status().message()));
    }
    session_ = std::move(session_or.value());

    auto handshake_status =
        ExchangeHandshakeMessages(session_.get(), stream_.get());
    if (!handshake_status.ok()) {
      return absl::Status(
          handshake_status.code(),
          absl::StrCat(
              "PiClientImpl::Initialize: ExchangeHandshakeMessages failed: ",
              handshake_status.message()));
    }
    LOG(INFO) << "Handshake completed.";
    return absl::OkStatus();
  }

  void Cleanup() override {
    if (stream_) {
      stream_->WritesDone();
      stream_->Finish().IgnoreError();
      stream_.reset();
    }
    session_.reset();
    context_.reset();
  }

  absl::StatusOr<std::string> Generate(
      const inference::InferenceRequest& inference_request) override {
    absl::Status media_status =
        internal::ValidateMediaRequest(inference_request, runtime_config_);
    if (!media_status.ok()) {
      return media_status;
    }

    PcsPrivateArateaRequest request = internal::BuildPrivateArateaRequest(
        feature_name_, inference_request, runtime_config_);

    auto write_status = session_->Write(request.SerializeAsString());
    if (!write_status.ok()) {
      return absl::Status(
          write_status.code(),
          absl::StrCat("PiClientImpl::Generate: session::Write failed: ",
                       write_status.message()));
    }

    auto pump_status = PumpOutgoingMessages(session_.get(), stream_.get());
    if (!pump_status.ok()) {
      return absl::Status(
          pump_status.status().code(),
          absl::StrCat("PiClientImpl::Generate: PumpOutgoingMessages failed: ",
                       pump_status.status().message()));
    }

    while (true) {
      oak::session::v1::SessionResponse response;
      if (!stream_->Read(&response)) {
        grpc::Status finish_status = stream_->Finish();
        absl::Status error_ret;
        if (!finish_status.ok()) {
          error_ret = internal::MapStreamError(
              static_cast<absl::StatusCode>(finish_status.error_code()),
              finish_status.error_message(),
              !inference_request.media_parts.empty());
        } else {
          error_ret = absl::CancelledError(
              "PiClientImpl::Generate: Server closed stream while waiting for "
              "reply.");
        }

        LOG(WARNING) << "PiClientImpl::Generate: Read from stream failed: "
                     << error_ret << ". Cleaning up and re-initializing.";

        absl::Status reinit_status = Initialize();
        if (!reinit_status.ok()) {
          LOG(ERROR) << "PiClientImpl::Generate: Failed to re-initialize after "
                        "read failure: "
                     << reinit_status;
        }
        return error_ret;
      }

      absl::Status put_status = session_->PutIncomingMessage(response);
      if (!put_status.ok()) {
        return absl::FailedPreconditionError(
            absl::StrCat("PiClientImpl::Generate: PutIncomingMessage to "
                         "OakSession failed:  ",
                         put_status.ToString()));
      }

      auto decrypted_message = session_->ReadToRustBytes();
      if (!decrypted_message.ok()) {
        return absl::FailedPreconditionError(
            absl::StrCat("PiClientImpl::Generate: Failed to read decrypted "
                         "message from Oak session: ",
                         decrypted_message.status().ToString()));
      }

      if (decrypted_message->has_value()) {
        std::string payload =
            static_cast<std::string>(decrypted_message->value());

        PcsPrivateArateaResponse response;
        if (!response.ParseFromString(payload)) {
          return absl::FailedPreconditionError(
              "PiClientImpl::Generate: Failed to parse "
              "PcsPrivateArateaResponse");
        }

        if (response.has_generate_content_response()) {
          const auto& generate_content_response =
              response.generate_content_response();
          if (generate_content_response.candidates_size() > 0) {
            const auto& candidate = generate_content_response.candidates(0);
            if (candidate.finish_reason() !=
                ::mdi::privatearatea::PcsCandidate::STOP) {
              LOG(WARNING)
                  << "Finish reason is not STOP: "
                  << ::mdi::privatearatea::PcsCandidate::FinishReason_Name(
                         candidate.finish_reason());
            }
            if (candidate.content().parts_size() > 0) {
              std::string result;
              for (const auto& part : candidate.content().parts()) {
                absl::StrAppend(&result, part.text());
              }
              return result;
            }
          }
          // Response has no candidates or no text parts (e.g. safety filter).
          LOG(WARNING) << "PiClientImpl::Generate: No text found in "
                          "GenerateContentResponse";
          return std::string("");
        }

        return absl::FailedPreconditionError(
            "PiClientImpl::Generate: Response missing GenerateContentResponse");
      }
      auto pump_status2 = PumpOutgoingMessages(session_.get(), stream_.get());
      if (!pump_status2.ok()) {
        return absl::Status(
            pump_status2.status().code(),
            absl::StrCat("PiClientImpl::Generate: PumpOutgoingMessages (read "
                         "loop) failed: ",
                         pump_status2.status().message()));
      }
    }
  }

 private:
  std::string server_address_;
  PcsPrivateInferenceFeatureName feature_name_;
  RuntimeConfig runtime_config_;
  std::unique_ptr<grpc::ClientContext> context_;
  std::shared_ptr<grpc::Channel> channel_;
  std::unique_ptr<oak::services::OakSessionV1Service::Stub> stub_;
  std::unique_ptr<grpc::ClientReaderWriter<SessionRequest, SessionResponse>>
      stream_;
  std::unique_ptr<ClientSession> session_;
};

}  // namespace

absl::Status ValidateMediaConfig(const InferenceConfiguration& config) {
  if (config.runtime_config().has_max_media_size_bytes() &&
      config.runtime_config().max_media_size_bytes() <= 0) {
    return absl::InvalidArgumentError(
        "max_media_size_bytes must be positive if set.");
  }
  for (const auto& task : config.inference_task()) {
    const auto& media_columns = task.column_config().media_columns();
    // Without an instruction, the model guesses what to do with the media.
    if (!media_columns.empty() && task.prompt().prompt_template().empty()) {
      return absl::InvalidArgumentError(
          "Tasks with media columns must have a prompt template.");
    }
    const auto& input_column_names = task.column_config().input_column_names();
    for (const auto& media_column : media_columns) {
      const std::string& name = media_column.name();
      if (name.empty() || media_column.mime_type().empty()) {
        return absl::InvalidArgumentError(
            "Media columns must have a name and a MIME type.");
      }
      if (!IsSupportedMediaMimeType(media_column.mime_type())) {
        return absl::InvalidArgumentError(
            absl::StrCat("Unsupported MIME type ", media_column.mime_type(),
                         " for media column ", name, "."));
      }
      if (std::find(input_column_names.begin(), input_column_names.end(),
                    name) != input_column_names.end()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Column ", name, " is both an input column and a media column."));
      }
      // Media is sent next to the prompt, not substituted into it.
      if (absl::StrContains(task.prompt().prompt_template(),
                            absl::StrCat("{", name, "}"))) {
        return absl::InvalidArgumentError(absl::StrCat(
            "The prompt template has a placeholder for media column ", name,
            "."));
      }
    }
  }
  return absl::OkStatus();
}

namespace internal {

absl::Status ValidateMediaRequest(const inference::InferenceRequest& request,
                                  const RuntimeConfig& runtime_config) {
  const size_t max_media_size_bytes =
      runtime_config.has_max_media_size_bytes()
          ? runtime_config.max_media_size_bytes()
          : kDefaultMaxMediaSizeBytes;
  // Non-internal errors fail only this request, so its row gets an empty
  // result instead of aborting the commit.
  for (const inference::MediaPart& media_part : request.media_parts) {
    if (media_part.data.empty()) {
      return absl::InvalidArgumentError("A media value is empty.");
    }
    if (media_part.data.size() > max_media_size_bytes) {
      return absl::InvalidArgumentError(
          "A media value is larger than max_media_size_bytes.");
    }
  }
  return absl::OkStatus();
}

absl::Status MapStreamError(absl::StatusCode code, absl::string_view message,
                            bool has_media) {
  std::string full_message = absl::StrCat(
      "PiClientImpl::Generate: Server closed stream with error: ", message);
  // TODO: Remove once the server guarantees malformed media returns
  // INVALID_ARGUMENT (or a malformed-request response) instead of INTERNAL.
  if (has_media && code == absl::StatusCode::kInternal) {
    return absl::InvalidArgumentError(full_message);
  }
  return absl::Status(code, full_message);
}

PcsPrivateArateaRequest BuildPrivateArateaRequest(
    int feature_name_id, const inference::InferenceRequest& inference_request,
    const RuntimeConfig& runtime_config) {
  PcsPrivateArateaRequest request;
  request.set_feature_name(
      static_cast<PcsPrivateInferenceFeatureName>(feature_name_id));

  PcsGenerateContentRequest* generate_request =
      request.mutable_generate_content_request();
  PcsContent* content = generate_request->add_contents();
  for (const inference::MediaPart& media_part : inference_request.media_parts) {
    PcsBlob* blob = content->add_parts()->mutable_inline_data();
    blob->set_mime_type(media_part.mime_type);
    blob->set_data(media_part.data);
  }
  content->add_parts()->set_text(inference_request.prompt);
  if (runtime_config.max_generated_tokens() > 0) {
    generate_request->mutable_generation_config()->set_max_output_tokens(
        runtime_config.max_generated_tokens());
  }
  if (runtime_config.temperature_diff() != 0.0) {
    generate_request->mutable_generation_config()->set_temperature(
        kDefaultTemperature + runtime_config.temperature_diff());
  }
  if (runtime_config.has_thinking_budget()) {
    generate_request->mutable_generation_config()
        ->mutable_thinking_config()
        ->set_thinking_budget(runtime_config.thinking_budget());
  }
  return request;
}

}  // namespace internal

absl::StatusOr<std::unique_ptr<PiClient>> CreatePiClient(
    std::string server_address, int feature_name_id,
    const RuntimeConfig& runtime_config) {
  if (!::com::google::android::as::oss::privateinference::service::api::
          PcsPrivateInferenceFeatureName_IsValid(feature_name_id)) {
    LOG(WARNING) << "Feature name ID " << feature_name_id
                 << " is not defined in the client's enum definition. "
                    "Proceeding anyway.";
  }
  PcsPrivateInferenceFeatureName feature_name =
      static_cast<PcsPrivateInferenceFeatureName>(feature_name_id);

  auto client = std::make_unique<PiClientImpl>(std::move(server_address),
                                               feature_name, runtime_config);
  return client;
}

}  // namespace confidential_federated_compute::private_inference
