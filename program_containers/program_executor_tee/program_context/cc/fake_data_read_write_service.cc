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

#include "program_executor_tee/program_context/cc/fake_data_read_write_service.h"

#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "containers/common/io/any_bundle.h"
#include "containers/crypto_test_utils.h"
#include "fcp/confidentialcompute/cose.h"
#include "fcp/protos/confidentialcompute/blob_header.pb.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "fcp/protos/confidentialcompute/construct_user_session.pb.h"
#include "fcp/protos/confidentialcompute/data_read_write.pb.h"
#include "gmock/gmock.h"
#include "google/protobuf/any.pb.h"
#include "grpcpp/grpcpp.h"
#include "grpcpp/server_context.h"
#include "grpcpp/support/sync_stream.h"
#include "openssl/rand.h"
#include "program_executor_tee/program_context/cc/kms_helper.h"

namespace confidential_federated_compute::program_executor_tee {

using ::fcp::confidential_compute::EncryptMessageResult;
using ::fcp::confidential_compute::MessageEncryptor;
using ::fcp::confidential_compute::ReleaseToken;
using ::fcp::confidentialcompute::BlobHeader;
using ::fcp::confidentialcompute::BlobMetadata;
using ::fcp::confidentialcompute::outgoing::ReadRequest;
using ::fcp::confidentialcompute::outgoing::ReadResponse;
using ::fcp::confidentialcompute::outgoing::WriteRequest;
using ::fcp::confidentialcompute::outgoing::WriteResponse;

FakeDataReadWriteService::FakeDataReadWriteService()
    : input_public_private_key_pair_(
          crypto_test_utils::GenerateKeyPair(kInputKeyId)),
      result_public_private_key_pair_(
          crypto_test_utils::GenerateKeyPair("result")),
      recovery_public_private_key_pair_(
          crypto_test_utils::GenerateKeyPair("recovery")),
      kms_signer_(fcp::confidential_compute::EcdsaP256R1Signer::Create()),
      vm_signer_(fcp::confidential_compute::EcdsaP256R1Signer::Create()),
      message_decryptor_(std::vector<absl::string_view>(
          {result_public_private_key_pair_.second})) {
  fcp::confidential_compute::Ec2Key kms_public_key = {
      .algorithm = -7 /* ES256 */,
      .curve = 1 /* P-256 */,
      .x = kms_signer_.GetPublicKey().substr(1, 32),
      .y = kms_signer_.GetPublicKey().substr(33, 32),
  };
  encoded_kms_public_key_ = kms_public_key.Encode().value();

  fcp::confidential_compute::Ec2Key vm_public_key = {
      .algorithm = -7 /* ES256 */,
      .curve = 1 /* P-256 */,
      .x = vm_signer_.GetPublicKey().substr(1, 32),
      .y = vm_signer_.GetPublicKey().substr(33, 32),
  };

  fcp::confidential_compute::Ec2Cwt signing_key_endorsement = {
      .algorithm = -7 /* ES256 */,
      .public_key = vm_public_key,
      .invocation_id = kTestInvocationId,
      .transform_index = 0,
  };
  signing_key_endorsement.signature = kms_signer_.Sign(
      signing_key_endorsement.BuildSigStructureForSigning("").value());

  signing_key_endorsement_ = signing_key_endorsement.Encode().value();
}

std::unique_ptr<oak::crypto::SigningKeyHandle>
FakeDataReadWriteService::GetOakSigningKeyHandle() const {
  auto mock_handle = std::make_unique<
      testing::NiceMock<crypto_test_utils::MockSigningKeyHandle>>();
  EXPECT_CALL(*mock_handle, Sign(testing::_))
      .WillRepeatedly(testing::Invoke([this](absl::string_view message) {
        std::string sig_bytes = vm_signer_.Sign(message);
        oak::crypto::v1::Signature signature;
        signature.set_signature(sig_bytes);
        return signature;
      }));
  return mock_handle;
}

grpc::Status FakeDataReadWriteService::Read(
    ::grpc::ServerContext*, const ReadRequest* request,
    grpc::ServerWriter<ReadResponse>* response_writer) {
  // Look up by uri or blob_id, whichever is set.
  std::string lookup_key =
      request->uri().empty() ? request->blob_id() : request->uri();
  ReadResponse response;
  {
    absl::MutexLock lock(mutex_);
    auto it = id_to_read_response_.find(lookup_key);
    if (it == id_to_read_response_.end()) {
      return grpc::Status(grpc::StatusCode::NOT_FOUND,
                          "Requested key " + lookup_key + " not found.");
    }
    // Store the lookup key from the request.
    read_request_ids_.push_back(lookup_key);
    response = it->second;
  }
  response_writer->Write(response);
  return grpc::Status::OK;
}

grpc::Status FakeDataReadWriteService::Write(
    ::grpc::ServerContext*, ::grpc::ServerReader<WriteRequest>* request_reader,
    WriteResponse*) {
  std::vector<WriteRequest> requests;
  WriteRequest request;
  while (request_reader->Read(&request)) {
    requests.push_back(request);
  }
  if (requests.size() > 1) {
    return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                        "Chunked WriteRequests are not supported by the "
                        "FakeDataReadWriteService");
  }

  // If the release token does not exist, this is a request to write an
  // intermediate result. Wrap it in an IntermediateResult message and store it
  // within a ReadResponse so that a future ReadRequest with a matching uri can
  // access it.
  if (!requests[0].has_release_token()) {
    fcp::confidentialcompute::outgoing::IntermediateResult result;
    *result.mutable_metadata() = requests[0].first_request_metadata();
    result.set_data(requests[0].data());
    result.set_signature(requests[0].signature());
    result.set_signing_key_endorsement(signing_key_endorsement_);

    fcp::confidentialcompute::outgoing::ReadResponse read_response;
    read_response.set_data(result.SerializeAsString());
    *read_response.mutable_first_response_metadata() =
        requests[0].first_request_metadata();
    read_response.set_finish_read(true);

    {
      absl::MutexLock lock(mutex_);
      id_to_read_response_[requests[0].key()] = std::move(read_response);
    }

    return grpc::Status::OK;
  }

  // This is a request to write an unencrypted result. Decrypt it and store it
  // in the released_data_ map.
  BlobMetadata metadata = requests[0].first_request_metadata();
  absl::Cord ciphertext = requests[0].data();
  const std::string& symmetric_key_associated_data =
      metadata.hpke_plus_aead_data()
          .kms_symmetric_key_associated_data()
          .associated_metadata()
          .value();
  absl::StatusOr<std::string> plaintext_message = message_decryptor_.Decrypt(
      ciphertext.Flatten(),
      metadata.hpke_plus_aead_data().ciphertext_associated_data(),
      metadata.hpke_plus_aead_data().encrypted_symmetric_key(),
      symmetric_key_associated_data,
      metadata.hpke_plus_aead_data().encapsulated_public_key(),
      metadata.hpke_plus_aead_data().key_id());
  if (!plaintext_message.ok()) {
    return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                        "Decryption failed: " +
                            std::string(plaintext_message.status().message()));
  }
  absl::StatusOr<ReleaseToken> token =
      ReleaseToken::Decode(requests[0].release_token());
  if (!token.ok()) {
    return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                        "Decoding release token failed: " +
                            std::string(token.status().message()));
  }
  {
    absl::MutexLock lock(mutex_);
    released_data_[requests[0].key()] = *plaintext_message;
    released_state_changes_[requests[0].key()] = {token->src_state,
                                                  token->dst_state};
  }
  return grpc::Status::OK;
}

absl::Status FakeDataReadWriteService::StoreEncryptedMessageForKms(
    absl::string_view blob_id, absl::string_view message) {
  absl::MutexLock lock(mutex_);
  if (id_to_read_response_.find(std::string(blob_id)) !=
      id_to_read_response_.end()) {
    return absl::InvalidArgumentError("Message already stored for blob id.");
  }

  BlobHeader header;
  header.set_blob_id(std::string(blob_id));
  header.set_key_id(kInputKeyId);
  std::string associated_data = header.SerializeAsString();

  MessageEncryptor encryptor;
  ABSL_ASSIGN_OR_RETURN(
      EncryptMessageResult encrypt_result,
      encryptor.Encrypt(message, input_public_private_key_pair_.first,
                        associated_data));

  google::protobuf::Any associated_metadata_any;
  associated_metadata_any.PackFrom(header);

  BlobMetadata metadata;
  metadata.set_compression_type(BlobMetadata::COMPRESSION_TYPE_NONE);
  metadata.set_total_size_bytes(encrypt_result.ciphertext.size());
  BlobMetadata::HpkePlusAeadMetadata* encryption_metadata =
      metadata.mutable_hpke_plus_aead_data();
  encryption_metadata->set_ciphertext_associated_data(associated_data);
  encryption_metadata->set_encrypted_symmetric_key(
      encrypt_result.encrypted_symmetric_key);
  encryption_metadata->set_encapsulated_public_key(encrypt_result.encapped_key);
  *encryption_metadata->mutable_kms_symmetric_key_associated_data()
       ->mutable_associated_metadata() = std::move(associated_metadata_any);
  encryption_metadata->set_key_id(header.key_id());

  ReadResponse response;
  *response.mutable_first_response_metadata() = std::move(metadata);
  response.set_data(std::move(encrypt_result.ciphertext));
  response.set_finish_read(true);

  id_to_read_response_[std::string(blob_id)] = std::move(response);
  return absl::OkStatus();
}

absl::Status FakeDataReadWriteService::StoreEncryptedSessionForKms(
    absl::string_view blob_id, absl::string_view privacy_id,
    int64_t window_start_seconds, int64_t window_end_seconds,
    absl::string_view checkpoint) {
  absl::MutexLock lock(mutex_);
  if (id_to_read_response_.find(std::string(blob_id)) !=
      id_to_read_response_.end()) {
    return absl::InvalidArgumentError("Message already stored for blob id.");
  }

  fcp::confidentialcompute::SessionTimeWindowMetadata time_window;
  time_window.mutable_session_window_start()->set_seconds(window_start_seconds);
  time_window.mutable_session_window_end()->set_seconds(window_end_seconds);
  fcp::confidentialcompute::AssociatedMetadata associated_metadata;
  associated_metadata.add_metadata()->PackFrom(time_window);
  google::protobuf::Any associated_metadata_any;
  associated_metadata_any.PackFrom(associated_metadata);

  fcp::confidentialcompute::PrivacyIdMetadata privacy_id_metadata;
  privacy_id_metadata.set_privacy_id(std::string(privacy_id));
  fcp::confidentialcompute::ProtectedMetadata protected_metadata;
  protected_metadata.add_metadata()->PackFrom(privacy_id_metadata);
  std::string data = std::string(confidential_federated_compute::BundleAny(
      protected_metadata, absl::Cord(checkpoint)));

  MessageEncryptor encryptor;
  ABSL_ASSIGN_OR_RETURN(
      EncryptMessageResult encrypt_result,
      encryptor.Encrypt(data, input_public_private_key_pair_.first,
                        associated_metadata_any.value()));

  BlobMetadata metadata;
  metadata.set_compression_type(BlobMetadata::COMPRESSION_TYPE_NONE);
  metadata.set_total_size_bytes(encrypt_result.ciphertext.size());
  BlobMetadata::HpkePlusAeadMetadata* encryption_metadata =
      metadata.mutable_hpke_plus_aead_data();
  encryption_metadata->set_ciphertext_associated_data(
      associated_metadata_any.value());
  encryption_metadata->set_encrypted_symmetric_key(
      encrypt_result.encrypted_symmetric_key);
  encryption_metadata->set_encapsulated_public_key(encrypt_result.encapped_key);
  *encryption_metadata->mutable_kms_symmetric_key_associated_data()
       ->mutable_associated_metadata() = std::move(associated_metadata_any);
  encryption_metadata->set_key_id(kInputKeyId);

  ReadResponse response;
  *response.mutable_first_response_metadata() = std::move(metadata);
  response.set_data(std::move(encrypt_result.ciphertext));
  response.set_finish_read(true);

  id_to_read_response_[std::string(blob_id)] = std::move(response);
  return absl::OkStatus();
}

absl::Status FakeDataReadWriteService::StorePlaintextMessage(
    absl::string_view blob_id, absl::string_view message) {
  absl::MutexLock lock(mutex_);
  if (id_to_read_response_.find(std::string(blob_id)) !=
      id_to_read_response_.end()) {
    return absl::InvalidArgumentError("Message already stored for blob id.");
  }

  BlobMetadata blob_metadata;
  blob_metadata.set_total_size_bytes(message.size());
  blob_metadata.mutable_unencrypted();
  blob_metadata.set_compression_type(BlobMetadata::COMPRESSION_TYPE_NONE);

  ReadResponse response;
  *response.mutable_first_response_metadata() = std::move(blob_metadata);
  response.set_finish_read(true);
  response.set_data(std::string(message));

  id_to_read_response_[std::string(blob_id)] = std::move(response);
  return absl::OkStatus();
}

absl::Status FakeDataReadWriteService::RemoveMessage(absl::string_view id) {
  absl::MutexLock lock(mutex_);
  auto it = id_to_read_response_.find(std::string(id));
  if (it == id_to_read_response_.end()) {
    return absl::NotFoundError("No message stored for id.");
  }
  id_to_read_response_.erase(it);
  return absl::OkStatus();
}

absl::Status FakeDataReadWriteService::AliasMessage(
    absl::string_view existing_id, absl::string_view alias_id) {
  absl::MutexLock lock(mutex_);
  auto it = id_to_read_response_.find(std::string(existing_id));
  if (it == id_to_read_response_.end()) {
    return absl::NotFoundError("No message stored for id.");
  }
  if (id_to_read_response_.find(std::string(alias_id)) !=
      id_to_read_response_.end()) {
    return absl::InvalidArgumentError("Message already stored for alias id.");
  }
  ReadResponse response = it->second;
  id_to_read_response_[std::string(alias_id)] = std::move(response);
  return absl::OkStatus();
}

}  // namespace confidential_federated_compute::program_executor_tee