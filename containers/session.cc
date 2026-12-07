// Copyright 2024 Google LLC.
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
#include "containers/session.h"

#include <filesystem>
#include <string>

#include "absl/log/log.h"
#include "absl/strings/escaping.h"
#include "absl/strings/string_view.h"
#include "containers/common/utf8_utils.h"
#include "fcp/base/status_converters.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "grpcpp/support/status.h"

namespace confidential_federated_compute {

using ::fcp::base::ToGrpcStatus;
using ::fcp::confidentialcompute::CommitRequest;
using ::fcp::confidentialcompute::CommitResponse;
using ::fcp::confidentialcompute::ConfigureRequest;
using ::fcp::confidentialcompute::ConfigureResponse;
using ::fcp::confidentialcompute::FinalizeRequest;
using ::fcp::confidentialcompute::FinalizeResponse;
using ::fcp::confidentialcompute::FinalResultConfiguration;
using ::fcp::confidentialcompute::SessionRequest;
using ::fcp::confidentialcompute::SessionResponse;
using ::fcp::confidentialcompute::WriteFinishedResponse;
using ::fcp::confidentialcompute::WriteRequest;

namespace {

// Returns `message` unchanged if it is valid UTF-8, and a C-style hex-escaped
// version of it otherwise.
//
// `google.rpc.Status.message` is a proto3 `string` field, so it must contain
// valid UTF-8. Error messages may embed arbitrary bytes (for example, from
// malformed inputs), and an invalid message would cause the entire response to
// fail to parse on the receiving end, which terminates the session instead of
// reporting the error.
std::string SanitizeStatusMessage(absl::string_view message) {
  if (IsValidUtf8(message)) {
    return std::string(message);
  }
  return absl::CHexEscape(message);
}

// Converts `status` to a `google.rpc.Status` with a valid UTF-8 message.
google::rpc::Status ToRpcStatus(absl::Status status) {
  grpc::Status grpc_status = ToGrpcStatus(std::move(status));
  google::rpc::Status rpc_status;
  rpc_status.set_code(grpc_status.error_code());
  rpc_status.set_message(SanitizeStatusMessage(grpc_status.error_message()));
  return rpc_status;
}

}  // namespace

WriteFinishedResponse ToWriteFinishedResponse(absl::Status status,
                                              long committed_size_bytes) {
  google::rpc::Status rpc_status = ToRpcStatus(std::move(status));
  if (rpc_status.code() != grpc::StatusCode::OK) {
    LOG(ERROR) << "Write failed with error: " << rpc_status.message();
  }
  WriteFinishedResponse response;
  *response.mutable_status() = std::move(rpc_status);
  response.set_committed_size_bytes(committed_size_bytes);
  return response;
}

SessionResponse ToSessionWriteFinishedResponse(absl::Status status,
                                               long committed_size_bytes) {
  SessionResponse session_response;
  *session_response.mutable_write() =
      ToWriteFinishedResponse(std::move(status), committed_size_bytes);
  return session_response;
}

CommitResponse ToCommitResponse(absl::Status status, int num_inputs_committed,
                                std::vector<absl::Status> ignored_errors) {
  CommitResponse response;
  *response.mutable_status() = ToRpcStatus(std::move(status));
  response.mutable_stats()->set_num_inputs_committed(num_inputs_committed);
  for (absl::Status& ignored_error : ignored_errors) {
    *response.mutable_stats()->add_ignored_errors() =
        ToRpcStatus(std::move(ignored_error));
  }
  return response;
}

SessionResponse ToSessionCommitResponse(
    absl::Status status, int num_inputs_committed,
    std::vector<absl::Status> ignored_errors) {
  SessionResponse session_response;
  *session_response.mutable_commit() = ToCommitResponse(
      std::move(status), num_inputs_committed, std::move(ignored_errors));
  return session_response;
}

}  // namespace confidential_federated_compute
