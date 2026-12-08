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

#include "program_executor_tee/program_context/cc/data_parser.h"

#include <optional>
#include <string>
#include <utility>

#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_format.h"
#include "cc/crypto/signing_key.h"
#include "containers/common/io/any_bundle.h"
#include "containers/crypto.h"
#include "fcp/base/digest.h"
#include "fcp/base/status_converters.h"
#include "fcp/protos/confidentialcompute/blob_header.pb.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "grpcpp/channel.h"
#include "grpcpp/client_context.h"
#include "grpcpp/create_channel.h"
#include "program_executor_tee/privacy_units.h"
#include "program_executor_tee/private_state.h"
#include "program_executor_tee/program_context/cc/kms_helper.h"
#include "tensorflow_federated/cc/core/impl/aggregation/core/tensor.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/checkpoint_parser.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/federated_compute_checkpoint_parser.h"

namespace confidential_federated_compute::program_executor_tee {

using ::confidential_federated_compute::Decryptor;
using ::fcp::confidentialcompute::AssociatedMetadata;
using ::fcp::confidentialcompute::BlobHeader;
using ::fcp::confidentialcompute::BlobMetadata;
using ::fcp::confidentialcompute::ProtectedMetadata;
using ::fcp::confidentialcompute::outgoing::IntermediateResult;
using ::fcp::confidentialcompute::outgoing::ReadRequest;
using ::fcp::confidentialcompute::outgoing::ReadResponse;
using ::fcp::confidentialcompute::outgoing::WriteRequest;
using ::fcp::confidentialcompute::outgoing::WriteResponse;
using ::grpc::ClientContext;
using ::tensorflow_federated::aggregation::CheckpointParser;
using ::tensorflow_federated::aggregation::
    FederatedComputeCheckpointParserFactory;
using ::tensorflow_federated::aggregation::Tensor;
using ::tensorflow_federated::aggregation::TensorProto;

namespace {

absl::StatusOr<std::unique_ptr<CheckpointParser>> GetCheckpointParser(
    fcp::confidentialcompute::outgoing::DataReadWrite::StubInterface* stub,
    Decryptor* blob_decryptor, const PrivacyUnits* privacy_units,
    std::string blob_id) {
  const PrivacyUnit* privacy_unit = nullptr;
  // TODO: b/595357276 - Require privacy_units once all programs use sessionized
  // inputs.
  if (privacy_units != nullptr) {
    auto it = privacy_units->find(blob_id);
    if (it == privacy_units->end()) {
      return absl::InvalidArgumentError(
          "The requested blob is not one of the run's privacy units.");
    }
    privacy_unit = &it->second;
  }

  ReadRequest read_request;
  read_request.set_blob_id(blob_id);

  ClientContext client_context;
  auto reader = stub->Read(&client_context, read_request);
  ReadResponse combined_read_response;
  absl::Cord combined_data;
  ReadResponse response;
  while (reader->Read(&response)) {
    if (response.has_first_response_metadata()) {
      *combined_read_response.mutable_first_response_metadata() =
          std::move(response.first_response_metadata());
    }
    combined_data.Append(response.data());
    if (response.finish_read()) {
      combined_read_response.set_finish_read(true);
    }
  }
  ABSL_RETURN_IF_ERROR(fcp::base::FromGrpcStatus(reader->Finish()));

  absl::Cord checkpoint_cord;
  // TODO: b/595357276 - Remove the non-sessionized `else if` / `else` branches
  // once all programs use sessionized inputs.
  if (privacy_unit != nullptr) {
    const BlobMetadata& metadata =
        combined_read_response.first_response_metadata();
    if (!metadata.has_hpke_plus_aead_data()) {
      return absl::InvalidArgumentError(
          "Blobs of programs over sessionized data must be encrypted.");
    }
    ABSL_ASSIGN_OR_RETURN(
        std::string decrypted_data,
        blob_decryptor->DecryptBlob(metadata, combined_data.Flatten(),
                                    metadata.hpke_plus_aead_data().key_id()));
    AssociatedMetadata associated_metadata;
    if (!associated_metadata.ParseFromString(
            metadata.hpke_plus_aead_data()
                .kms_symmetric_key_associated_data()
                .associated_metadata()
                .value())) {
      return absl::InvalidArgumentError(
          "Failed to parse the authenticated associated metadata of the "
          "requested blob.");
    }
    ProtectedMetadata protected_metadata;
    if (!UnbundleAny(protected_metadata, decrypted_data)) {
      return absl::InvalidArgumentError(
          "Failed to unbundle the protected metadata of the requested blob.");
    }
    ABSL_RETURN_IF_ERROR(CheckPrivacyUnitBlob(
        *privacy_unit, associated_metadata, protected_metadata));
    checkpoint_cord = absl::Cord(std::move(decrypted_data));
  } else if (combined_read_response.first_response_metadata()
                 .has_unencrypted()) {
    checkpoint_cord = combined_data;
  } else {
    const BlobMetadata& metadata =
        combined_read_response.first_response_metadata();
    ABSL_ASSIGN_OR_RETURN(
        std::string fc_checkpoint,
        blob_decryptor->DecryptBlob(metadata, combined_data.Flatten(),
                                    metadata.hpke_plus_aead_data().key_id()));

    // Successful decryption authenticates the BlobHeader carried in the
    // associated metadata. Verify that it names the blob that was requested,
    // so that the untrusted side cannot serve one blob in response to requests
    // for other blob ids (e.g. to make a single upload count multiple times).
    // The (unauthenticated) Any type_url is ignored; only the authenticated
    // value bytes are parsed.
    BlobHeader blob_header;
    if (!blob_header.ParseFromString(metadata.hpke_plus_aead_data()
                                         .kms_symmetric_key_associated_data()
                                         .associated_metadata()
                                         .value())) {
      return absl::InvalidArgumentError(
          "Failed to parse the authenticated BlobHeader of the requested "
          "blob.");
    }
    if (blob_header.blob_id() != blob_id) {
      return absl::InvalidArgumentError(
          "The authenticated blob_id does not match the requested blob_id.");
    }

    checkpoint_cord = absl::Cord(std::move(fc_checkpoint));
  }

  FederatedComputeCheckpointParserFactory parser_factory;
  return parser_factory.Create(std::move(checkpoint_cord));
}

}  // namespace

DataParser::DataParser(
    confidential_federated_compute::Decryptor* blob_decryptor,
    std::string outgoing_server_address,
    std::vector<std::string> reencryption_keys, std::string kms_public_key,
    std::string invocation_id, PrivateState* private_state,
    std::shared_ptr<oak::crypto::SigningKeyHandle> signing_key_handle,
    const PrivacyUnits* privacy_units)
    : blob_decryptor_(blob_decryptor),
      privacy_units_(privacy_units),
      private_state_(private_state),
      signing_key_handle_(signing_key_handle) {
  absl::Base64Unescape(kms_public_key, &kms_public_key_);
  absl::Base64Unescape(invocation_id, &invocation_id_);
  // All hashes and encryption keys are Base64Escaped before being passed over
  // the pybind boundary, so they must be decoded here.
  for (const auto& reencryption_key : reencryption_keys) {
    std::string decoded_reencryption_key;
    absl::Base64Unescape(reencryption_key, &decoded_reencryption_key);
    reencryption_keys_.push_back(decoded_reencryption_key);
  }

  grpc::ChannelArguments args;
  args.SetMaxSendMessageSize(kMaxGrpcMessageSize);
  args.SetMaxReceiveMessageSize(kMaxGrpcMessageSize);
  stub_ = fcp::confidentialcompute::outgoing::DataReadWrite::NewStub(
      grpc::CreateCustomChannel(outgoing_server_address,
                                grpc::InsecureChannelCredentials(), args));
}

absl::StatusOr<TensorProto> DataParser::ResolveBlobIdToTensor(
    std::string blob_id, std::string key) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CheckpointParser> parser,
                        GetCheckpointParser(stub_.get(), blob_decryptor_,
                                            privacy_units_, blob_id));
  ABSL_ASSIGN_OR_RETURN(Tensor agg_tensor, parser->GetTensor(key));
  return agg_tensor.ToProto();
}

absl::StatusOr<
    absl::flat_hash_map<std::string, tensorflow_federated::aggregation::Tensor>>
DataParser::ResolveBlobIdToDict(std::string blob_id) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CheckpointParser> parser,
                        GetCheckpointParser(stub_.get(), blob_decryptor_,
                                            privacy_units_, blob_id));
  return parser->LoadAllTensors();
}

absl::Status DataParser::ReleaseUnencryptedInternal(std::string data,
                                                    std::string key) {
  // The release token moves KMS from the current committed state to a newly
  // committed one. Read the current state before committing the new state
  // (function argument evaluation order is unspecified).
  std::optional<std::string> src_state = private_state_->GetState();
  std::string dst_state = private_state_->CommitNewState();
  WriteRequest write_request;
  ABSL_RETURN_IF_ERROR(CreateWriteRequestForRelease(
      &write_request, *signing_key_handle_,
      reencryption_keys_[kReleaseValueEncryptionKeyIndex], key, data,
      std::move(src_state), std::move(dst_state)));

  ClientContext client_context;
  WriteResponse response;
  std::unique_ptr<::grpc::ClientWriterInterface<WriteRequest>> writer =
      stub_->Write(&client_context, &response);

  if (!writer->Write(write_request)) {
    return absl::InternalError("Failed to write WriteRequest");
  }
  if (!writer->WritesDone() || !writer->Finish().ok()) {
    return absl::InternalError("Failed to complete Write");
  }
  return absl::OkStatus();
}

absl::Status DataParser::ReleaseUnencrypted(std::string data, std::string key) {
  absl::MutexLock lock(private_state_mutex_);
  if (private_state_->HasPriorSaveRecovery()) {
    return absl::FailedPreconditionError(
        "Releasing unencrypted information without associated recovery "
        "information is unsupported if there has been a prior attempt to "
        "save recovery information.");
  }
  return ReleaseUnencryptedInternal(std::move(data), std::move(key));
}

absl::Status DataParser::SaveRecoveryInfo(
    std::string recovery_value, std::string recovery_key,
    std::vector<std::pair<std::string, std::string>> release_queue) {
  absl::MutexLock lock(private_state_mutex_);
  if (!private_state_->AllowSaveRecovery()) {
    return absl::FailedPreconditionError(
        "Saving recovery information is unsupported if a previous program "
        "execution previously released information but the corresponding "
        "recovery information has not yet been loaded.");
  }
  // Build the RecoveryInfo proto from the raw value and the committed recovery
  // blob ID from the private state.
  RecoveryInfo recovery_info;
  recovery_info.set_value(std::move(recovery_value));
  auto committed_blob_id = private_state_->GetCommittedRecoveryBlobId();
  if (committed_blob_id.has_value()) {
    recovery_info.set_committed_blob_id(*committed_blob_id);
  }

  WriteRequest write_request;
  std::string blob_id;
  ABSL_RETURN_IF_ERROR(CreateWriteRequestForEncryptedValue(
      &write_request, &blob_id, *signing_key_handle_,
      reencryption_keys_[kRecoveryInfoEncryptionKeyIndex], recovery_key,
      recovery_info.SerializeAsString()));
  ClientContext client_context;
  WriteResponse response;
  std::unique_ptr<::grpc::ClientWriterInterface<WriteRequest>> writer =
      stub_->Write(&client_context, &response);

  if (!writer->Write(write_request)) {
    return absl::InternalError("Failed to write WriteRequest");
  }
  if (!writer->WritesDone() || !writer->Finish().ok()) {
    return absl::InternalError("Failed to complete Write");
  }

  // Update the private state with the new recovery blob id. Next time an
  // unencrypted value is released, the updated private state will be committed
  // to KMS and recovery from earlier RecoveryInfo messages will become
  // unallowed.
  private_state_->SetRecoveryBlobId(blob_id);

  for (const auto& [data, key] : release_queue) {
    ABSL_RETURN_IF_ERROR(ReleaseUnencryptedInternal(data, key));
  }

  return absl::OkStatus();
}

absl::StatusOr<std::string> DataParser::RestoreRecoveryInfo(
    std::string recovery_key) {
  ReadRequest read_request;
  read_request.set_uri(recovery_key);
  ClientContext client_context;
  auto reader = stub_->Read(&client_context, read_request);
  ReadResponse response;
  absl::Cord combined_data;
  BlobMetadata first_response_metadata;
  bool is_first = true;
  while (reader->Read(&response)) {
    if (is_first) {
      first_response_metadata = response.first_response_metadata();
      is_first = false;
    }
    combined_data.Append(response.data());
    if (response.finish_read()) {
      break;
    }
  }
  ABSL_RETURN_IF_ERROR(fcp::base::FromGrpcStatus(reader->Finish()));

  // Parse the BlobHeader to get the blob ID.
  BlobHeader blob_header;
  if (!first_response_metadata.hpke_plus_aead_data()
           .kms_symmetric_key_associated_data()
           .associated_metadata()
           .UnpackTo(&blob_header)) {
    return absl::InvalidArgumentError(
        "Failed to unpack BlobHeader from "
        "kms_symmetric_key_associated_data.associated_metadata.");
  }

  IntermediateResult intermediate_result;
  if (!intermediate_result.ParseFromString(combined_data)) {
    return absl::InvalidArgumentError(
        "Failed to parse IntermediateResult from combined data.");
  }

  absl::Cord intermediate_data = intermediate_result.data();
  ABSL_ASSIGN_OR_RETURN(
      std::string decrypted_data,
      blob_decryptor_->DecryptBlob(
          first_response_metadata, intermediate_data.Flatten(),
          first_response_metadata.hpke_plus_aead_data().key_id()));

  // Hash the decrypted data before verification to match the signing side
  // (kms_helper.cc), which pre-hashes data before sending it to the Oak
  // orchestrator's Sign RPC to avoid exceeding the gRPC message size limit.
  std::string decrypted_data_digest = fcp::ComputeSHA256(decrypted_data);
  ABSL_ASSIGN_OR_RETURN(
      BlobProvenance blob_provenance,
      VerifyBlobProvenance(decrypted_data_digest,
                           intermediate_result.signature(),
                           intermediate_result.signing_key_endorsement(),
                           kms_public_key_, invocation_id_));
  if (blob_provenance.transform_index != 0) {
    return absl::InvalidArgumentError(
        "The recovery info blob must be produced by the first transform in the "
        "pipeline.");
  }

  RecoveryInfo recovery_info;
  if (!recovery_info.ParseFromString(decrypted_data)) {
    return absl::InvalidArgumentError(
        "Failed to parse RecoveryInfo from decrypted data.");
  }

  bool restored;
  {
    absl::MutexLock lock(private_state_mutex_);
    restored = private_state_->AttemptRestoreRecovery(blob_header.blob_id(),
                                                      recovery_info);
  }
  if (!restored) {
    return absl::InvalidArgumentError(
        "The recovery info does not match the expected state for recovery.");
  }

  return recovery_info.value();
}

}  // namespace confidential_federated_compute::program_executor_tee
