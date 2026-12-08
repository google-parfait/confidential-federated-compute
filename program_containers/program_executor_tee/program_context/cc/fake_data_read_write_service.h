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

#ifndef CONFIDENTIAL_FEDERATED_COMPUTE_LEARNING_CONTAINERS_PROGRAM_EXECUTOR_TEE_PROGRAM_CONTEXT_CC_FAKE_DATA_READ_WRITE_SERVICE_H_
#define CONFIDENTIAL_FEDERATED_COMPUTE_LEARNING_CONTAINERS_PROGRAM_EXECUTOR_TEE_PROGRAM_CONTEXT_CC_FAKE_DATA_READ_WRITE_SERVICE_H_

#include <map>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "containers/crypto_test_utils.h"
#include "fcp/confidentialcompute/crypto.h"
#include "fcp/protos/confidentialcompute/data_read_write.grpc.pb.h"
#include "fcp/protos/confidentialcompute/data_read_write.pb.h"
#include "grpcpp/grpcpp.h"
#include "grpcpp/server_context.h"
#include "grpcpp/support/sync_stream.h"

namespace confidential_federated_compute::program_executor_tee {

constexpr char kInputKeyId[] = "input";
constexpr char kTestInvocationId[] = "test_invocation_id";

// Fake DataReadWrite service that retains information about past requests
// and can send mock responses.
class FakeDataReadWriteService
    : public fcp::confidentialcompute::outgoing::DataReadWrite::Service {
 public:
  FakeDataReadWriteService();

  grpc::Status Read(
      ::grpc::ServerContext*,
      const ::fcp::confidentialcompute::outgoing::ReadRequest* request,
      grpc::ServerWriter<::fcp::confidentialcompute::outgoing::ReadResponse>*
          response_writer) override ABSL_LOCKS_EXCLUDED(mutex_);

  grpc::Status Write(
      ::grpc::ServerContext*,
      ::grpc::ServerReader<fcp::confidentialcompute::outgoing::WriteRequest>*
          request_reader,
      fcp::confidentialcompute::outgoing::WriteResponse*) override
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Encrypts the provided message and stores it within a ReadResponse in an
  // internal map such that the ReadResponse will be returned in response to a
  // later ReadRequest for the given blob_id.
  absl::Status StoreEncryptedMessageForKms(absl::string_view blob_id,
                                           absl::string_view message)
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Stores a session blob as produced by ConstructUserSession: `checkpoint`
  // bundled with a PrivacyIdMetadata for `privacy_id`, encrypted with a
  // SessionTimeWindowMetadata for the given window as its associated metadata.
  // The ReadResponse will be returned in response to a later ReadRequest for
  // `blob_id`.
  absl::Status StoreEncryptedSessionForKms(absl::string_view blob_id,
                                           absl::string_view privacy_id,
                                           int64_t window_start_seconds,
                                           int64_t window_end_seconds,
                                           absl::string_view checkpoint)
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Stores the provided message within a ReadResponse in an internal map such
  // that the ReadResponse will be returned in response to a later ReadRequest
  // for the given uri.
  absl::Status StorePlaintextMessage(absl::string_view uri,
                                     absl::string_view message)
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Removes the entry with the given id from the internal map of ReadResponses.
  absl::Status RemoveMessage(absl::string_view id) ABSL_LOCKS_EXCLUDED(mutex_);

  // Makes a ReadRequest for `alias_id` return the same ReadResponse that is
  // already stored for `existing_id`. This simulates an untrusted server that
  // serves one blob in response to requests for a different blob id.
  absl::Status AliasMessage(absl::string_view existing_id,
                            absl::string_view alias_id)
      ABSL_LOCKS_EXCLUDED(mutex_);

  std::pair<std::string, std::string> GetInputPublicPrivateKeyPair() {
    return input_public_private_key_pair_;
  }

  std::pair<std::string, std::string> GetResultPublicPrivateKeyPair() {
    return result_public_private_key_pair_;
  }

  std::pair<std::string, std::string> GetRecoveryPublicPrivateKeyPair() {
    return recovery_public_private_key_pair_;
  }

  std::string GetKmsPublicKey() const { return encoded_kms_public_key_; }

  std::unique_ptr<oak::crypto::SigningKeyHandle> GetOakSigningKeyHandle() const;

  std::string GetSigningKeyEndorsement() const {
    return signing_key_endorsement_;
  }

  // Returns a list of ids (blob ids or uris) from received ReadRequest args.
  std::vector<std::string> GetReadRequestIds() ABSL_LOCKS_EXCLUDED(mutex_) {
    absl::MutexLock lock(mutex_);
    return read_request_ids_;
  }

  // Returns a map of key to plaintext messages received by the Write endpoint.
  std::map<std::string, std::string> GetReleasedData()
      ABSL_LOCKS_EXCLUDED(mutex_) {
    absl::MutexLock lock(mutex_);
    return released_data_;
  }

  // Returns a map of key to state change pairs received by the Write endpoint.
  std::map<std::string, std::pair<std::optional<std::optional<std::string>>,
                                  std::optional<std::string>>>
  GetReleasedStateChanges() ABSL_LOCKS_EXCLUDED(mutex_) {
    absl::MutexLock lock(mutex_);
    return released_state_changes_;
  }

 private:
  // The keypair to use when storing uploads in the KMS case.
  std::pair<std::string, std::string> input_public_private_key_pair_;

  // The keypair to use when releasing results in the KMS case.
  std::pair<std::string, std::string> result_public_private_key_pair_;

  // The keypair to use for recovery info.
  std::pair<std::string, std::string> recovery_public_private_key_pair_;

  // The endorsement for the signing key.
  std::string signing_key_endorsement_;
  // The encoded KMS public key.
  std::string encoded_kms_public_key_;

  // Signers held to keep them alive for the mock handle.
  fcp::confidential_compute::EcdsaP256R1Signer kms_signer_;
  fcp::confidential_compute::EcdsaP256R1Signer vm_signer_;

  mutable absl::Mutex mutex_;

  // Map that stores the ReadResponse to return for a ReadRequest with a
  // particular id (a blob id for client data or uri for intermediate encrypted
  // recovery info).
  std::map<std::string, fcp::confidentialcompute::outgoing::ReadResponse>
      id_to_read_response_ ABSL_GUARDED_BY(mutex_);

  // List of ids (blob ids or uris) from received ReadRequest args.
  std::vector<std::string> read_request_ids_ ABSL_GUARDED_BY(mutex_);

  // A decryptor that can be used to retrieve the plaintext message from a
  // WriteRequest.
  fcp::confidential_compute::MessageDecryptor message_decryptor_;

  // A map of key to plaintext messages received by the Write endpoint.
  std::map<std::string, std::string> released_data_ ABSL_GUARDED_BY(mutex_);

  // A map of key to state change pairs (initial state, updated state) received
  // by the Write endpoint.
  std::map<std::string, std::pair<std::optional<std::optional<std::string>>,
                                  std::optional<std::string>>>
      released_state_changes_ ABSL_GUARDED_BY(mutex_);
};

}  // namespace confidential_federated_compute::program_executor_tee

#endif  // CONFIDENTIAL_FEDERATED_COMPUTE_LEARNING_CONTAINERS_PROGRAM_EXECUTOR_TEE_PROGRAM_CONTEXT_CC_FAKE_DATA_READ_WRITE_SERVICE_H_