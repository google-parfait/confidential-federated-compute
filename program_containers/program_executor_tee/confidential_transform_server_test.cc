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
#include <memory>
#include <string>
#include <utility>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "containers/crypto_test_utils.h"
#include "fcp/base/random_token.h"
#include "fcp/base/status_converters.h"
#include "fcp/confidentialcompute/crypto.h"
#include "fcp/confidentialcompute/private_state.h"
#include "fcp/protos/confidentialcompute/blob_header.pb.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "fcp/protos/confidentialcompute/construct_user_session.pb.h"
#include "fcp/protos/confidentialcompute/program_executor_tee_config.pb.h"
#include "gmock/gmock.h"
#include "google/protobuf/any.pb.h"
#include "grpcpp/client_context.h"
#include "gtest/gtest.h"
#include "program_executor_tee/program_context/cc/generate_checkpoint.h"
#include "program_executor_tee/testing_base.h"
#include "tensorflow_federated/proto/v0/executor.pb.h"
#include "testing/parse_text_proto.h"

namespace confidential_federated_compute::program_executor_tee {

namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::fcp::confidential_compute::EncryptMessageResult;
using ::fcp::confidential_compute::MessageEncryptor;
using ::fcp::confidentialcompute::BlobHeader;
using ::fcp::confidentialcompute::BlobMetadata;
using ::fcp::confidentialcompute::EncryptedAssociatedMetadata;
using ::fcp::confidentialcompute::InitializeRequest;
using ::fcp::confidentialcompute::InitializeResponse;
using ::fcp::confidentialcompute::PrivacyIdMetadata;
using ::fcp::confidentialcompute::PrivacyUnitInput;
using ::fcp::confidentialcompute::ProgramExecutorTeeInitializeConfig;
using ::fcp::confidentialcompute::SessionRequest;
using ::fcp::confidentialcompute::SessionResponse;
using ::fcp::confidentialcompute::SessionTimeWindowMetadata;
using ::fcp::confidentialcompute::WriteRequest;
using ::grpc::StatusCode;
using ::testing::HasSubstr;

// Register the global python environment.
::testing::Environment* const python_env =
    ::testing::AddGlobalTestEnvironment(new PythonEnvironment());

TYPED_TEST_SUITE(ProgramExecutorTeeTest,
                 ::testing::Types<ProgramExecutorTeeConfidentialTransform>);

TYPED_TEST(ProgramExecutorTeeTest,
           StreamInitializeWithKmsInvalidInitializeConfig) {
  grpc::ClientContext context;
  InitializeResponse response;

  InitializeRequest request;

  AuthorizeConfidentialTransformResponse::ProtectedResponse protected_response;
  *protected_response.add_result_encryption_keys() = "recovery_info_key";
  *protected_response.add_result_encryption_keys() = "release_value_key";
  AuthorizeConfidentialTransformResponse::AssociatedData associated_data;
  associated_data.mutable_config_constraints()->PackFrom(
      CreateProgramExecutorTeeConfigConstraints("my_program"));
  associated_data.add_authorized_logical_pipeline_policies_hashes("hash_1");
  auto encrypted_request = this->oak_client_encryptor_
                               ->Encrypt(protected_response.SerializeAsString(),
                                         associated_data.SerializeAsString())
                               .value();
  *request.mutable_protected_response() = encrypted_request;

  auto writer = this->stub_->StreamInitialize(&context, &response);
  EXPECT_TRUE(WritePipelinePrivateState(writer.get(), /*state=*/""));
  absl::Status status =
      WriteInitializeRequest(std::move(writer), std::move(request));
  ASSERT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  ASSERT_THAT(status.message(),
              HasSubstr("Cannot unpack ProgramExecutorTeeInitializeConfig"));
}

TYPED_TEST(ProgramExecutorTeeTest,
           StreamInitializeWithKmsInvalidConfigConstraints) {
  grpc::ClientContext context;
  InitializeResponse response;

  InitializeRequest request;
  request.mutable_configuration()->PackFrom(
      CreateProgramExecutorTeeInitializeConfig("my_program"));

  AuthorizeConfidentialTransformResponse::ProtectedResponse protected_response;
  *protected_response.add_result_encryption_keys() = "recovery_info_key";
  *protected_response.add_result_encryption_keys() = "release_value_key";
  AuthorizeConfidentialTransformResponse::AssociatedData associated_data;
  associated_data.add_authorized_logical_pipeline_policies_hashes("hash_1");
  auto encrypted_request = this->oak_client_encryptor_
                               ->Encrypt(protected_response.SerializeAsString(),
                                         associated_data.SerializeAsString())
                               .value();
  *request.mutable_protected_response() = encrypted_request;

  auto writer = this->stub_->StreamInitialize(&context, &response);
  EXPECT_TRUE(WritePipelinePrivateState(writer.get(), /*state=*/""));
  absl::Status status =
      WriteInitializeRequest(std::move(writer), std::move(request));
  ASSERT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  ASSERT_THAT(status.message(),
              HasSubstr("Cannot unpack ProgramExecutorTeeConfigConstraints"));
}

TYPED_TEST(ProgramExecutorTeeTest, StreamInitializeWithKmsMismatchingProgram) {
  absl::Status status = this->InitializeWith(
      CreateProgramExecutorTeeInitializeConfig("my_program"),
      CreateProgramExecutorTeeConfigConstraints("mismatching_program"));
  ASSERT_EQ(status.code(), absl::StatusCode::kFailedPrecondition);
  ASSERT_THAT(
      status.message(),
      HasSubstr(
          "Configured program must match the program specified in the policy"));
}

TYPED_TEST(ProgramExecutorTeeTest,
           StreamInitializeWithKmsMismatchingReferenceValues) {
  auto config_constraints =
      CreateProgramExecutorTeeConfigConstraints("my_program");
  config_constraints.set_worker_reference_values(
      "mismatching_worker_reference_values");
  absl::Status status = this->InitializeWith(
      CreateProgramExecutorTeeInitializeConfig("my_program"),
      config_constraints);
  ASSERT_EQ(status.code(), absl::StatusCode::kFailedPrecondition);
  ASSERT_THAT(status.message(),
              HasSubstr("Configured worker reference values must match the "
                        "ones specified in the policy"));
}

TYPED_TEST(ProgramExecutorTeeTest, StreamInitializeWithKmsDuplicateBlobIds) {
  absl::Status status = this->InitializeWith(
      CreateProgramExecutorTeeInitializeConfig(
          "my_program", /*blob_ids=*/{"blob_1", "blob_2", "blob_1"}),
      CreateProgramExecutorTeeConfigConstraints("my_program"));
  ASSERT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  ASSERT_THAT(
      status.message(),
      HasSubstr("Duplicate blob_id found in initialize_config: blob_1"));
}

TYPED_TEST(ProgramExecutorTeeTest, StreamInitializeWithKmsExhaustedBudget) {
  BudgetState initial_budget;
  initial_budget.set_counter(100);
  absl::Status status = this->InitializeWith(
      CreateProgramExecutorTeeInitializeConfig("my_program"),
      CreateProgramExecutorTeeConfigConstraints("my_program"),
      /*state=*/initial_budget.SerializeAsString());
  ASSERT_EQ(status.code(), absl::StatusCode::kFailedPrecondition);
  ASSERT_THAT(
      status.message(),
      HasSubstr(
          "Programs may recover, but cannot run from scratch multiple times."));
}

TYPED_TEST(ProgramExecutorTeeTest,
           ValidStreamInitializeWithKmsNoReferenceValueConstraints) {
  ASSERT_TRUE(
      this->InitializeWith(
              CreateProgramExecutorTeeInitializeConfig(
                  "my_program", /*blob_ids=*/{}, /*outgoing_server_address=*/"",
                  /*worker_reference_values_path=*/
                  "program_executor_tee/testdata/test_reference_values.txtpb"),
              CreateProgramExecutorTeeConfigConstraints("my_program"))
          .ok());
}

TYPED_TEST(ProgramExecutorTeeTest, ValidStreamInitializeAndConfigureWithKms) {
  ASSERT_TRUE(
      this->InitializeWith(
              CreateProgramExecutorTeeInitializeConfig(
                  "my_program", /*blob_ids=*/{}, /*outgoing_server_address=*/"",
                  /*worker_reference_values_path=*/
                  "program_executor_tee/testdata/test_reference_values.txtpb"),
              CreateProgramExecutorTeeConfigConstraints(
                  "my_program", /*worker_reference_values_path=*/
                  "program_executor_tee/testdata/test_reference_values.txtpb"))
          .ok());

  grpc::ClientContext session_context;
  SessionRequest session_request;
  SessionResponse session_response;
  session_request.mutable_configure()->set_chunk_size(1000);

  std::unique_ptr<::grpc::ClientReaderWriter<SessionRequest, SessionResponse>>
      stream = this->stub_->Session(&session_context);
  ASSERT_TRUE(stream->Write(session_request));
  ASSERT_TRUE(stream->Read(&session_response));
  ASSERT_TRUE(session_response.has_configure());
}

// Returns the key pair whose private key the tests below give the transform
// as a decryption key, for encrypting privacy IDs.
const std::pair<std::string, std::string>& PrivacyIdKeyPair() {
  static const auto* key_pair = new std::pair<std::string, std::string>(
      crypto_test_utils::GenerateKeyPair("privacy_id_key"));
  return *key_pair;
}

// Returns a serialized PrivacyUnitInput for `privacy_id`, encrypted the way
// ConstructUserSession does, with a time window of `length_seconds` starting at
// `start_seconds`.
std::string PrivacyUnitEntry(int64_t start_seconds, int64_t length_seconds,
                             const std::string& privacy_id = "user_1") {
  PrivacyIdMetadata privacy_id_metadata;
  privacy_id_metadata.set_privacy_id(privacy_id);
  BlobHeader header;
  header.set_key_id("privacy_id_key");
  std::string associated_data = header.SerializeAsString();
  absl::StatusOr<EncryptMessageResult> encrypted =
      MessageEncryptor().Encrypt(privacy_id_metadata.SerializeAsString(),
                                 PrivacyIdKeyPair().first, associated_data);
  CHECK_OK(encrypted);
  PrivacyUnitInput input;
  EncryptedAssociatedMetadata::Entry* entry = input.mutable_privacy_id();
  google::protobuf::Any privacy_id_any;
  privacy_id_any.PackFrom(privacy_id_metadata);
  entry->set_type_url(privacy_id_any.type_url());
  entry->set_ciphertext(encrypted->ciphertext);
  entry->mutable_metadata()->set_compression_type(
      BlobMetadata::COMPRESSION_TYPE_NONE);
  BlobMetadata::HpkePlusAeadMetadata* hpke =
      entry->mutable_metadata()->mutable_hpke_plus_aead_data();
  hpke->set_ciphertext_associated_data(associated_data);
  hpke->set_encrypted_symmetric_key(encrypted->encrypted_symmetric_key);
  hpke->set_encapsulated_public_key(encrypted->encapped_key);
  hpke->set_key_id("privacy_id_key");
  hpke->mutable_kms_symmetric_key_associated_data()
      ->mutable_associated_metadata()
      ->PackFrom(header);
  SessionTimeWindowMetadata* window = input.mutable_time_window_metadata();
  window->mutable_session_window_start()->set_seconds(start_seconds);
  window->mutable_session_window_end()->set_seconds(start_seconds +
                                                    length_seconds);
  return input.SerializeAsString();
}

// Returns an initialization config for a program over sessionized data with
// one privacy unit, whose one-day window starting at `start_seconds` is also
// the run's window.
ProgramExecutorTeeInitializeConfig CreateSessionizedInitializeConfig(
    int64_t start_seconds = 86400, int64_t length_seconds = 86400) {
  ProgramExecutorTeeInitializeConfig init_config =
      CreateProgramExecutorTeeInitializeConfig("my_program");
  init_config.add_blob_ids(PrivacyUnitEntry(start_seconds, length_seconds));
  return init_config;
}

// Returns config constraints for a program over sessionized data.
fcp::confidentialcompute::ProgramExecutorTeeConfigConstraints
CreateSessionizedConfigConstraints(
    uint32_t access_budget = 1, uint64_t min_privacy_unit_window_minutes = 1440,
    std::string program = "my_program") {
  fcp::confidentialcompute::ProgramExecutorTeeConfigConstraints
      config_constraints =
          CreateProgramExecutorTeeConfigConstraints(std::move(program));
  config_constraints.mutable_access_budget()->set_times(access_budget);
  config_constraints.set_min_privacy_unit_window_minutes(
      min_privacy_unit_window_minutes);
  return config_constraints;
}

TYPED_TEST(ProgramExecutorTeeTest, ValidStreamInitializeSessionized) {
  EXPECT_THAT(
      this->InitializeWith(CreateSessionizedInitializeConfig(),
                           CreateSessionizedConfigConstraints(), /*state=*/"",
                           /*decryption_keys=*/{PrivacyIdKeyPair().second}),
      IsOk());
}

TYPED_TEST(ProgramExecutorTeeTest, SessionizedRequiresLimitedAccessBudget) {
  auto config_constraints =
      CreateProgramExecutorTeeConfigConstraints("my_program");
  config_constraints.set_min_privacy_unit_window_minutes(1440);
  EXPECT_THAT(
      this->InitializeWith(
          CreateSessionizedInitializeConfig(), config_constraints,
          /*state=*/"", /*decryption_keys=*/{PrivacyIdKeyPair().second}),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("limited access_budget")));
}

TYPED_TEST(ProgramExecutorTeeTest, SessionizedRejectsUnlimitedAccessBudget) {
  auto config_constraints =
      CreateProgramExecutorTeeConfigConstraints("my_program");
  config_constraints.set_min_privacy_unit_window_minutes(1440);
  config_constraints.mutable_access_budget();  // Unlimited.
  EXPECT_THAT(
      this->InitializeWith(
          CreateSessionizedInitializeConfig(), config_constraints,
          /*state=*/"", /*decryption_keys=*/{PrivacyIdKeyPair().second}),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("limited access_budget")));
}

TYPED_TEST(ProgramExecutorTeeTest, SessionizedRejectsZeroAccessBudget) {
  EXPECT_THAT(
      this->InitializeWith(
          CreateSessionizedInitializeConfig(),
          CreateSessionizedConfigConstraints(/*access_budget=*/0),
          /*state=*/"", /*decryption_keys=*/{PrivacyIdKeyPair().second}),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("limited access_budget")));
}

TYPED_TEST(ProgramExecutorTeeTest, AccessBudgetRequiresMinAggWindow) {
  auto config_constraints =
      CreateProgramExecutorTeeConfigConstraints("my_program");
  config_constraints.mutable_access_budget()->set_times(1);
  EXPECT_THAT(this->InitializeWith(
                  CreateProgramExecutorTeeInitializeConfig("my_program"),
                  config_constraints),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("without min_privacy_unit_window_minutes")));
}

TYPED_TEST(ProgramExecutorTeeTest, SessionizedRequiresPrivacyUnits) {
  EXPECT_THAT(this->InitializeWith(
                  CreateProgramExecutorTeeInitializeConfig("my_program"),
                  CreateSessionizedConfigConstraints(), /*state=*/"",
                  /*decryption_keys=*/{PrivacyIdKeyPair().second}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("at least one privacy unit")));
}

TYPED_TEST(ProgramExecutorTeeTest, SessionizedRejectsMalformedPrivacyUnit) {
  ProgramExecutorTeeInitializeConfig init_config =
      CreateSessionizedInitializeConfig();
  init_config.add_blob_ids("not a PrivacyUnitInput");
  EXPECT_THAT(
      this->InitializeWith(init_config, CreateSessionizedConfigConstraints(),
                           /*state=*/"",
                           /*decryption_keys=*/{PrivacyIdKeyPair().second}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Failed to parse a PrivacyUnitInput")));
}

TYPED_TEST(ProgramExecutorTeeTest, PrivacyUnitWindowsMustBeMinuteAligned) {
  EXPECT_THAT(this->InitializeWith(
                  CreateSessionizedInitializeConfig(/*start_seconds=*/86401),
                  CreateSessionizedConfigConstraints(), /*state=*/"",
                  /*decryption_keys=*/{PrivacyIdKeyPair().second}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("minute-aligned")));
}

TYPED_TEST(ProgramExecutorTeeTest, SessionizedRejectsShortPrivacyUnitWindow) {
  // Policy requires at least 1440 minutes (86400s), so a 3600s window must be
  // rejected.
  EXPECT_THAT(
      this->InitializeWith(
          CreateSessionizedInitializeConfig(/*start_seconds=*/86400,
                                            /*length_seconds=*/3600),
          CreateSessionizedConfigConstraints(
              /*access_budget=*/1, /*min_privacy_unit_window_minutes=*/1440),
          /*state=*/"", /*decryption_keys=*/{PrivacyIdKeyPair().second}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("shorter than min_privacy_unit_window_minutes")));
}

TYPED_TEST(ProgramExecutorTeeTest, SessionizedRejectsStateOfUploadProgram) {
  BudgetState state;
  state.set_counter(1);
  state.set_recovery_blob_id("blob_id");
  EXPECT_THAT(
      this->InitializeWith(CreateSessionizedInitializeConfig(),
                           CreateSessionizedConfigConstraints(),
                           state.SerializeAsString(),
                           /*decryption_keys=*/{PrivacyIdKeyPair().second}),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("belongs to a non-sessionized program")));
}

TYPED_TEST(ProgramExecutorTeeTest, UploadProgramRejectsSessionizedState) {
  BudgetState state;
  state.set_counter(1);
  state.mutable_sessionized();
  EXPECT_THAT(
      this->InitializeWith(
          CreateProgramExecutorTeeInitializeConfig("my_program"),
          CreateProgramExecutorTeeConfigConstraints("my_program"),
          state.SerializeAsString()),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("belongs to a program over sessionized data")));
}

TYPED_TEST(ProgramExecutorTeeTest, SessionizedRejectsOverlappingPrivacyUnits) {
  ProgramExecutorTeeInitializeConfig init_config =
      CreateSessionizedInitializeConfig();
  init_config.add_blob_ids(PrivacyUnitEntry(86400 + 3600, 86400));
  EXPECT_THAT(
      this->InitializeWith(init_config, CreateSessionizedConfigConstraints(),
                           /*state=*/"",
                           /*decryption_keys=*/{PrivacyIdKeyPair().second}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("overlapping windows")));
}

TYPED_TEST_SUITE(ProgramExecutorTeeSessionTest,
                 ::testing::Types<ProgramExecutorTeeConfidentialTransform>);

TYPED_TEST(ProgramExecutorTeeSessionTest, SessionWriteFailsUnsupported) {
  ASSERT_TRUE(this->CreateSession("unused program").ok());
  SessionRequest session_request;
  SessionResponse session_response;
  BlobMetadata metadata = PARSE_TEXT_PROTO(R"pb(
    compression_type: COMPRESSION_TYPE_NONE
    unencrypted {}
  )pb");
  WriteRequest* write_request = session_request.mutable_write();
  *write_request->mutable_first_request_metadata() = metadata;
  write_request->set_commit(true);

  ASSERT_TRUE(this->stream_->Write(session_request));
  ASSERT_FALSE(this->stream_->Read(&session_response));

  grpc::Status status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::UNIMPLEMENTED);
  ASSERT_THAT(
      status.error_message(),
      HasSubstr(
          "Writing to a session is not supported in program executor TEE"));
}

TYPED_TEST(ProgramExecutorTeeSessionTest, InvalidProgramFails) {
  ASSERT_TRUE(this->CreateSession(R"(
def incorrectly_named_trusted_program(external_handle):
  return 10
  )")
                  .ok());

  SessionRequest session_request;
  SessionResponse session_response;
  session_request.mutable_finalize();

  ASSERT_TRUE(this->stream_->Write(session_request));
  ASSERT_FALSE(this->stream_->Read(&session_response));

  grpc::Status status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(status.error_message(),
              HasSubstr("PythonManager hit exception executing task"));
  ASSERT_THAT(
      status.error_message(),
      HasSubstr("The provided program must have a trusted_program function"));
}

TYPED_TEST(ProgramExecutorTeeSessionTest, ValidFinalizeSession) {
  ASSERT_TRUE(this->CreateSession(R"(
def trusted_program(external_handle):
  result_1 = "a" + "b" + "c"
  result_2 = "d" + "e" + "f"
  external_handle.release_unencrypted(result_1.encode(), b"result_1")
  external_handle.release_unencrypted(result_2.encode(), b"result_2")
  )")
                  .ok());
  SessionRequest session_request;
  SessionResponse session_response;
  session_request.mutable_finalize();

  ASSERT_TRUE(this->stream_->Write(session_request));
  ASSERT_TRUE(this->stream_->Read(&session_response));

  auto released_data = this->fake_data_read_write_service_.GetReleasedData();
  ASSERT_EQ(released_data["result_1"], "abc");
  ASSERT_EQ(released_data["result_2"], "def");

  auto released_state_changes =
      this->fake_data_read_write_service_.GetReleasedStateChanges();
  // There is no initial state.
  ASSERT_FALSE(released_state_changes["result_1"].first.value().has_value());
  // The first release operation triggers a state change that should decrease
  // the number of remaining runs and increment the counter.
  BudgetState expected_first_release_budget;
  expected_first_release_budget.set_counter(1);
  ASSERT_EQ(released_state_changes["result_1"].second.value(),
            expected_first_release_budget.SerializeAsString());
  ASSERT_EQ(released_state_changes["result_2"].first.value().value(),
            expected_first_release_budget.SerializeAsString());
  // The second release operations triggers a state change that should keep
  // the number of remaining runs the same and further increment the counter.
  BudgetState expected_second_release_budget;
  expected_second_release_budget.set_counter(2);
  ASSERT_EQ(released_state_changes["result_2"].second.value(),
            expected_second_release_budget.SerializeAsString());

  ASSERT_TRUE(session_response.has_finalize());
}

TYPED_TEST(ProgramExecutorTeeSessionTest,
           ValidFinalizeSessionWithBlobIdInputs) {
  // Generate random 16-byte blob IDs.
  std::string blob_id_1 = fcp::RandomToken::Generate().ToString();
  std::string blob_id_2 = fcp::RandomToken::Generate().ToString();

  using InputData = std::tuple<std::string, std::string>;
  InputData input_1{blob_id_1,
                    BuildClientCheckpointFromInts({10, 20}, "my_key_name")};
  InputData input_2{blob_id_2,
                    BuildClientCheckpointFromInts({30, 40}, "my_key_name")};

  for (auto [blob_id, data] : {input_1, input_2}) {
    CHECK_OK(this->fake_data_read_write_service_.StoreEncryptedMessageForKms(
        blob_id, data));
  }

  ASSERT_TRUE(this->CreateSession(
                      R"(
import struct

FORMAT_STRING = '<i'
BYTE_COUNT = 4

def trusted_program(external_handle):
  sum = 0
  for blob_id in external_handle.blob_ids:
    tensor = external_handle.resolve_blob_id_to_tensor(blob_id, "my_key_name")

    for unpacked_tuple in struct.iter_unpack(FORMAT_STRING, tensor.content):
      sum += unpacked_tuple[0]

  external_handle.release_unencrypted(struct.pack(FORMAT_STRING, sum), b"result")
  )",
                      /*kms_private_state=*/"",
                      /*blob_ids=*/
                      {blob_id_1, blob_id_2})
                  .ok());

  SessionRequest session_request;
  SessionResponse session_response;
  session_request.mutable_finalize();

  ASSERT_TRUE(this->stream_->Write(session_request));
  ASSERT_TRUE(this->stream_->Read(&session_response));

  auto released_data = this->fake_data_read_write_service_.GetReleasedData();

  int32_t result;
  std::memcpy(&result, released_data["result"].data(), sizeof(int32_t));
  ASSERT_EQ(result, 100);
}

TYPED_TEST(ProgramExecutorTeeSessionTest,
           ValidFinalizeSessionWithNumpyDictAndSqlite) {
  // Generate random 16-byte blob IDs.
  std::string blob_id_1 = fcp::RandomToken::Generate().ToString();
  std::string blob_id_2 = fcp::RandomToken::Generate().ToString();

  // Each checkpoint contains two tensors: "age" and "score".
  using InputData = std::tuple<std::string, std::string>;
  InputData input_1{blob_id_1,
                    BuildMultiTensorCheckpoint(
                        {{"age", {25, 30, 35}}, {"score", {80, 90, 70}}})};
  InputData input_2{blob_id_2,
                    BuildMultiTensorCheckpoint(
                        {{"age", {20, 40, 25}}, {"score", {95, 60, 85}}})};

  for (auto [blob_id, data] : {input_1, input_2}) {
    CHECK_OK(this->fake_data_read_write_service_.StoreEncryptedMessageForKms(
        blob_id, data));
  }

  ASSERT_TRUE(this->CreateSession(
                      R"(
import sqlite3
import struct

FORMAT_STRING = '<i'

def trusted_program(external_handle):
  total = 0
  for blob_id in external_handle.blob_ids:
    conn = sqlite3.connect(':memory:')
    cursor = conn.cursor()
    cursor.execute('CREATE TABLE data (age INTEGER, score INTEGER)')

    arrays = external_handle.resolve_blob_id_to_numpy_dict(blob_id)
    cursor.executemany('INSERT INTO data VALUES (?, ?)',
                       zip(arrays['age'].tolist(), arrays['score'].tolist()))

    cursor.execute('SELECT AVG(score) FROM data WHERE age >= 30')
    row = cursor.fetchone()
    if row[0] is not None:
      total += int(row[0])
    conn.close()

  external_handle.release_unencrypted(
      struct.pack(FORMAT_STRING, total), b"result")
  )",
                      /*kms_private_state=*/"",
                      /*blob_ids=*/
                      {blob_id_1, blob_id_2})
                  .ok());

  SessionRequest session_request;
  SessionResponse session_response;
  session_request.mutable_finalize();

  ASSERT_TRUE(this->stream_->Write(session_request));
  ASSERT_TRUE(this->stream_->Read(&session_response));

  auto released_data = this->fake_data_read_write_service_.GetReleasedData();

  // Each checkpoint is queried independently with AVG(score) WHERE age >= 30:
  //   Checkpoint 1: rows (30, 90), (35, 70) => AVG = 80
  //   Checkpoint 2: rows (40, 60), ages 20 and 25 filtered out => AVG = 60
  //   Total: 140
  int32_t result;
  std::memcpy(&result, released_data["result"].data(), sizeof(int32_t));
  ASSERT_EQ(result, 140);
}

TYPED_TEST(ProgramExecutorTeeSessionTest, ValidFinalizeSessionWithRecovery) {
  std::string program = R"(
def trusted_program(external_handle):
  recovery_val = external_handle.restore_recovery_info("recovery_key")
  if recovery_val is not None:
    start_index = int(recovery_val.decode()) + 1
  else:
    start_index = 0
  
  for i in range(start_index, 3):
    external_handle.save_recovery_info(str(i).encode(), f"recovery_key", [(f"value_{i}".encode(), f"key_{i}")])
    if i == 1:
      raise Exception("Simulated interruption")
  )";

  // Session 1: First run. No recovery info available yet, so should fail to
  // recover and then run the loop for i=0 and i=1 before the simulated
  // interruption.
  ASSERT_TRUE(this->CreateSession(program).ok());
  SessionRequest session_request;
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  SessionResponse session_response;
  // Read should fail because the program throws an exception.
  ASSERT_FALSE(this->stream_->Read(&session_response));
  grpc::Status status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(status.error_message(), HasSubstr("Simulated interruption"));

  auto released_data = this->fake_data_read_write_service_.GetReleasedData();
  ASSERT_EQ(released_data.size(), 2);
  ASSERT_EQ(released_data["key_0"], "value_0");
  ASSERT_EQ(released_data["key_1"], "value_1");

  // Session 2: Second run. Recovery should be successful from recovery_key
  // and resume from index 2.
  auto released_state_changes =
      this->fake_data_read_write_service_.GetReleasedStateChanges();
  std::string kms_state = released_state_changes["key_1"].second.value();
  ASSERT_TRUE(this->CreateSession(program, kms_state).ok());
  session_request.Clear();
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  session_response.Clear();
  ASSERT_TRUE(this->stream_->Read(&session_response));
  ASSERT_TRUE(session_response.has_finalize());

  released_data = this->fake_data_read_write_service_.GetReleasedData();
  ASSERT_EQ(released_data.size(), 3);
  ASSERT_EQ(released_data["key_2"], "value_2");
}

TYPED_TEST(ProgramExecutorTeeSessionTest,
           FinalizeSessionWithStaleRecoveryNotAllowed) {
  std::string program = R"(
def trusted_program(external_handle):
  recovery_val = external_handle.restore_recovery_info("recovery_key_0")
  if recovery_val is not None:
    start_index = int(recovery_val.decode()) + 1
  else:
    start_index = 0
  
  for i in range(start_index, 3):
    external_handle.save_recovery_info(str(i).encode(), f"recovery_key_{i}", [(f"value_{i}".encode(), f"key_{i}")])
    if i == 1:
      raise Exception("Simulated interruption")
  )";

  // Session 1: First run. No recovery info available yet, so should fail to
  // recover and then run the loop for i=0 and i=1 before the simulated
  // interruption.
  ASSERT_TRUE(this->CreateSession(program).ok());
  SessionRequest session_request;
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  SessionResponse session_response;
  // Read should fail because the program throws an exception.
  ASSERT_FALSE(this->stream_->Read(&session_response));
  grpc::Status status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(status.error_message(), HasSubstr("Simulated interruption"));

  auto released_data = this->fake_data_read_write_service_.GetReleasedData();
  ASSERT_EQ(released_data.size(), 2);
  ASSERT_EQ(released_data["key_0"], "value_0");
  ASSERT_EQ(released_data["key_1"], "value_1");

  // Session 2: Second run. Recovery should be unsuccessful from recovery_key_0
  // since a later recovery info (the one corresponding to recovery_key_1) has
  // been committed.
  auto released_state_changes =
      this->fake_data_read_write_service_.GetReleasedStateChanges();
  std::string kms_state = released_state_changes["key_1"].second.value();
  ASSERT_TRUE(this->CreateSession(program, kms_state).ok());
  session_request.Clear();
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  session_response.Clear();
  // Read should fail because the expected state is not provided for recovery.
  ASSERT_FALSE(this->stream_->Read(&session_response));
  status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(status.error_message(),
              HasSubstr("does not match the expected state for recovery"));
}

TYPED_TEST(ProgramExecutorTeeSessionTest,
           FinalizeSessionWithFailureBeforeSavingRecovery) {
  std::string program = R"(
def trusted_program(external_handle):
  recovery_val = external_handle.restore_recovery_info("recovery_key_0")
  if recovery_val is not None:
    start_index = int(recovery_val.decode()) + 1
  else:
    start_index = 0
  
  for i in range(start_index, 3):
    raise Exception(f"Simulated interruption for round {i}")
    external_handle.save_recovery_info(str(i).encode(), f"recovery_key_{i}", [(f"value_{i}".encode(), f"key_{i}")])
  )";

  // Session 1: First run. No recovery info available yet, so should fail to
  // recover and then hit a simulated interruption before finishing the round
  // for i=0.
  ASSERT_TRUE(this->CreateSession(program).ok());
  SessionRequest session_request;
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  SessionResponse session_response;
  // Read should fail because the program throws an exception.
  ASSERT_FALSE(this->stream_->Read(&session_response));
  grpc::Status status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(status.error_message(),
              HasSubstr("Simulated interruption for round 0"));

  auto released_data = this->fake_data_read_write_service_.GetReleasedData();
  ASSERT_EQ(released_data.size(), 0);

  // Session 2: Second run. Recovery should be unsuccessful from recovery_key_0
  // since no recovery info has been committed yet. The program should run but
  // fail again at the same spot.
  ASSERT_TRUE(this->CreateSession(program).ok());
  session_request.Clear();
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  session_response.Clear();
  // Read should fail because the program throws an exception.
  ASSERT_FALSE(this->stream_->Read(&session_response));
  status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(status.error_message(),
              HasSubstr("Simulated interruption for round 0"));

  released_data = this->fake_data_read_write_service_.GetReleasedData();
  ASSERT_EQ(released_data.size(), 0);
}

TYPED_TEST(ProgramExecutorTeeSessionTest,
           ReleaseUnencryptedUnsupportedAfterSaveRecovery) {
  std::string program = R"(
def trusted_program(external_handle):
  external_handle.save_recovery_info(b"checkpoint", "recovery_key", [])
  external_handle.release_unencrypted(b"value_1", "key_1")
  )";

  ASSERT_TRUE(this->CreateSession(program).ok());
  SessionRequest session_request;
  session_request.mutable_finalize();

  ASSERT_TRUE(this->stream_->Write(session_request));
  SessionResponse session_response;
  // Read should fail because the program throws an exception due to the error.
  ASSERT_FALSE(this->stream_->Read(&session_response));
  grpc::Status status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(status.error_message(),
              HasSubstr("Releasing unencrypted information without associated "
                        "recovery information is unsupported if there has been "
                        "a prior attempt to save recovery information."));
}

TYPED_TEST(ProgramExecutorTeeSessionTest,
           DuplicateFinalizeSessionNotAllowed_BasicProgram) {
  std::string program = R"(
def trusted_program(external_handle):
  external_handle.release_unencrypted(b"value_0", "key_0")
  external_handle.release_unencrypted(b"value_1", "key_1")
  )";

  // Session 1: First run.
  ASSERT_TRUE(this->CreateSession(program).ok());
  SessionRequest session_request;
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  SessionResponse session_response;
  ASSERT_TRUE(this->stream_->Read(&session_response));

  auto released_data = this->fake_data_read_write_service_.GetReleasedData();
  ASSERT_EQ(released_data.size(), 2);
  ASSERT_EQ(released_data["key_0"], "value_0");
  ASSERT_EQ(released_data["key_1"], "value_1");

  // Session 2: Second run attempted from scratch. Should fail to release
  // anything because of exhausted budget.
  auto released_state_changes =
      this->fake_data_read_write_service_.GetReleasedStateChanges();
  std::string kms_state = released_state_changes["key_1"].second.value();
  absl::Status status = this->CreateSession(program, kms_state);
  EXPECT_EQ(status.code(), absl::StatusCode::kFailedPrecondition);
  ASSERT_THAT(
      status.message(),
      HasSubstr(
          "Programs may recover, but cannot run from scratch multiple times"));
}

TYPED_TEST(ProgramExecutorTeeSessionTest,
           DuplicateFinalizeSessionNotAllowed_RecoveryProgram) {
  std::string program = R"(
def trusted_program(external_handle):
  recovery_val = external_handle.restore_recovery_info("recovery_key")
  if recovery_val is not None:
    start_index = int(recovery_val.decode()) + 1
  else:
    start_index = 0
  
  for i in range(start_index, 3):
    external_handle.save_recovery_info(str(i).encode(), f"recovery_key", [(f"value_{i}".encode(), f"key_{i}")])
    if i == 1:
      raise Exception("Simulated interruption")
  )";

  // Session 1: First run. No recovery info available yet, so recovery_val will
  // be None and the program will start from scratch. It will run the loop for
  // i=0 and i=1 before the simulated interruption.
  ASSERT_TRUE(this->CreateSession(program).ok());
  SessionRequest session_request;
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  SessionResponse session_response;
  // Read should fail because the program throws an exception.
  ASSERT_FALSE(this->stream_->Read(&session_response));
  grpc::Status status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(status.error_message(), HasSubstr("Simulated interruption"));

  auto released_data = this->fake_data_read_write_service_.GetReleasedData();
  ASSERT_EQ(released_data.size(), 2);
  ASSERT_EQ(released_data["key_0"], "value_0");
  ASSERT_EQ(released_data["key_1"], "value_1");

  // Remove the recovery information so that we can simulate attempting a second
  // run of the program from scratch.
  ASSERT_TRUE(
      this->fake_data_read_write_service_.RemoveMessage("recovery_key").ok());

  // Session 2: Second run attempted from scratch. No new information should be
  // released because the budget indicates that the program should must
  // successfully load recovery information first.
  auto released_state_changes =
      this->fake_data_read_write_service_.GetReleasedStateChanges();
  std::string kms_state = released_state_changes["key_1"].second.value();
  ASSERT_TRUE(this->CreateSession(program, kms_state).ok());
  session_request.Clear();
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  session_response.Clear();
  // Read should fail because the expected state is not provided for recovery.
  ASSERT_FALSE(this->stream_->Read(&session_response));
  status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(
      status.error_message(),
      HasSubstr("Saving recovery information is unsupported if a previous "
                "program execution previously released information but the "
                "corresponding recovery information has not yet been loaded"));
}

TYPED_TEST(ProgramExecutorTeeSessionTest,
           ValidFinalizeSessionizedWithBlobIdInputs) {
  std::string entry_1 = PrivacyUnitEntry(/*start_seconds=*/0,
                                         /*length_seconds=*/3600, "user_1");
  std::string entry_2 = PrivacyUnitEntry(/*start_seconds=*/0,
                                         /*length_seconds=*/3600, "user_2");
  CHECK_OK(this->fake_data_read_write_service_.StoreEncryptedSessionForKms(
      entry_1, "user_1", /*window_start_seconds=*/0,
      /*window_end_seconds=*/3600,
      BuildClientCheckpointFromInts({10, 20}, "my_key_name")));
  CHECK_OK(this->fake_data_read_write_service_.StoreEncryptedSessionForKms(
      entry_2, "user_2", /*window_start_seconds=*/0,
      /*window_end_seconds=*/3600,
      BuildClientCheckpointFromInts({30, 40}, "my_key_name")));

  std::string program = R"(
import struct

FORMAT_STRING = '<i'

def trusted_program(external_handle):
  total = 0
  for blob_id in external_handle.blob_ids:
    tensor = external_handle.resolve_blob_id_to_tensor(blob_id, "my_key_name")
    for unpacked_tuple in struct.iter_unpack(FORMAT_STRING, tensor.content):
      total += unpacked_tuple[0]
  external_handle.release_unencrypted(struct.pack(FORMAT_STRING, total), b"result")
  )";

  ASSERT_TRUE(
      this->CreateSession(program, /*kms_private_state=*/"",
                          /*blob_ids=*/{entry_1, entry_2},
                          /*file_id_to_filepath=*/{},
                          CreateSessionizedConfigConstraints(
                              /*access_budget=*/1,
                              /*min_privacy_unit_window_minutes=*/60, program),
                          /*extra_decryption_keys=*/{PrivacyIdKeyPair().second})
          .ok());

  SessionRequest session_request;
  SessionResponse session_response;
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  ASSERT_TRUE(this->stream_->Read(&session_response));
  ASSERT_TRUE(session_response.has_finalize());

  auto released_data = this->fake_data_read_write_service_.GetReleasedData();
  int32_t result = 0;
  std::memcpy(&result, released_data["result"].data(), sizeof(int32_t));
  ASSERT_EQ(result, 100);

  auto released_state_changes =
      this->fake_data_read_write_service_.GetReleasedStateChanges();
  ASSERT_FALSE(released_state_changes["result"].first.value().has_value());
  BudgetState new_state;
  ASSERT_TRUE(new_state.ParseFromString(
      released_state_changes["result"].second.value()));
  ASSERT_TRUE(new_state.has_sessionized());
  ASSERT_TRUE(new_state.sessionized().has_time_budget());
}

TYPED_TEST(ProgramExecutorTeeSessionTest, SessionizedRejectsUndeclaredBlobId) {
  std::string declared_entry = PrivacyUnitEntry(
      /*start_seconds=*/0, /*length_seconds=*/3600, "user_1");
  CHECK_OK(this->fake_data_read_write_service_.StoreEncryptedSessionForKms(
      "undeclared_blob_id", "user_2", /*window_start_seconds=*/0,
      /*window_end_seconds=*/3600,
      BuildClientCheckpointFromInts({10, 20}, "my_key_name")));

  // The program tries to resolve a valid encrypted session blob that was not
  // declared in blob_ids at initialization time.
  std::string program = R"(
def trusted_program(external_handle):
  external_handle.resolve_blob_id_to_tensor("undeclared_blob_id", "my_key_name")
  )";

  ASSERT_TRUE(
      this->CreateSession(program, /*kms_private_state=*/"",
                          /*blob_ids=*/{declared_entry},
                          /*file_id_to_filepath=*/{},
                          CreateSessionizedConfigConstraints(
                              /*access_budget=*/1,
                              /*min_privacy_unit_window_minutes=*/60, program),
                          /*extra_decryption_keys=*/{PrivacyIdKeyPair().second})
          .ok());

  SessionRequest session_request;
  SessionResponse session_response;
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  ASSERT_FALSE(this->stream_->Read(&session_response));
  grpc::Status status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(status.error_message(),
              HasSubstr("not one of the run's privacy units"));
}

TYPED_TEST(ProgramExecutorTeeSessionTest,
           SessionizedTimeBudgetEnforcedAcrossRuns) {
  std::string program = R"(
def trusted_program(external_handle):
  external_handle.release_unencrypted(b"ok", b"result")
  )";
  auto constraints = CreateSessionizedConfigConstraints(
      /*access_budget=*/1, /*min_privacy_unit_window_minutes=*/60, program);

  // Run 1: two privacy units with staggered windows [0, 3600) and [1800, 5400)
  // have a bounding run window of [0, 5400), spending the single budget unit
  // across [0, 5400).
  ASSERT_TRUE(
      this->CreateSession(program, /*kms_private_state=*/"",
                          /*blob_ids=*/
                          {PrivacyUnitEntry(0, 3600, "user_1"),
                           PrivacyUnitEntry(1800, 3600, "user_2")},
                          /*file_id_to_filepath=*/{}, constraints,
                          /*extra_decryption_keys=*/{PrivacyIdKeyPair().second})
          .ok());
  SessionRequest session_request;
  SessionResponse session_response;
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  ASSERT_TRUE(this->stream_->Read(&session_response));
  ASSERT_TRUE(session_response.has_finalize());

  std::string kms_state =
      this->fake_data_read_write_service_.GetReleasedStateChanges()["result"]
          .second.value();

  // Run 2: window [3600, 7200) overlaps user_2's [1800, 5400) portion of Run
  // 1's bounding window [0, 5400) and must fail on release.
  ASSERT_TRUE(
      this->CreateSession(program, kms_state,
                          /*blob_ids=*/{PrivacyUnitEntry(3600, 3600, "user_1")},
                          /*file_id_to_filepath=*/{}, constraints,
                          /*extra_decryption_keys=*/{PrivacyIdKeyPair().second})
          .ok());
  session_request.Clear();
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  session_response.Clear();
  ASSERT_FALSE(this->stream_->Read(&session_response));
  grpc::Status status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(status.error_message(), HasSubstr("budget"));

  // Run 3: disjoint window [5400, 9000) still has budget and succeeds.
  ASSERT_TRUE(
      this->CreateSession(program, kms_state,
                          /*blob_ids=*/{PrivacyUnitEntry(5400, 3600, "user_1")},
                          /*file_id_to_filepath=*/{}, constraints,
                          /*extra_decryption_keys=*/{PrivacyIdKeyPair().second})
          .ok());
  session_request.Clear();
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  session_response.Clear();
  ASSERT_TRUE(this->stream_->Read(&session_response));
  ASSERT_TRUE(session_response.has_finalize());
}

TYPED_TEST(ProgramExecutorTeeSessionTest,
           SessionizedRecoveryAcrossSameAndDifferentWindows) {
  std::string program = R"(
def trusted_program(external_handle):
  recovery_val = external_handle.restore_recovery_info("recovery_key")
  start_index = int(recovery_val.decode()) + 1 if recovery_val is not None else 0
  for i in range(start_index, 3):
    external_handle.save_recovery_info(
        str(i).encode(), "recovery_key", [(f"value_{i}".encode(), f"key_{i}")]
    )
    if i == 1:
      raise Exception("Simulated interruption")
  )";
  auto constraints = CreateSessionizedConfigConstraints(
      /*access_budget=*/1, /*min_privacy_unit_window_minutes=*/60, program);

  // Run 1 on [0, 3600): saves recovery info and releases key_0, key_1, then
  // fails with a simulated interruption.
  ASSERT_TRUE(
      this->CreateSession(program, /*kms_private_state=*/"",
                          /*blob_ids=*/{PrivacyUnitEntry(0, 3600, "user_1")},
                          /*file_id_to_filepath=*/{}, constraints,
                          /*extra_decryption_keys=*/{PrivacyIdKeyPair().second})
          .ok());
  SessionRequest session_request;
  SessionResponse session_response;
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  ASSERT_FALSE(this->stream_->Read(&session_response));
  grpc::Status status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(status.error_message(), HasSubstr("Simulated interruption"));

  std::string kms_state =
      this->fake_data_read_write_service_.GetReleasedStateChanges()["key_1"]
          .second.value();

  // Run 2 on a DIFFERENT window [3600, 7200) must not be allowed to restore
  // recovery info saved for [0, 3600).
  ASSERT_TRUE(
      this->CreateSession(program, kms_state,
                          /*blob_ids=*/{PrivacyUnitEntry(3600, 3600, "user_1")},
                          /*file_id_to_filepath=*/{}, constraints,
                          /*extra_decryption_keys=*/{PrivacyIdKeyPair().second})
          .ok());
  session_request.Clear();
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  session_response.Clear();
  ASSERT_FALSE(this->stream_->Read(&session_response));
  status = this->stream_->Finish();
  ASSERT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  ASSERT_THAT(status.error_message(),
              HasSubstr("does not match the expected state for recovery"));

  // Run 3 on the SAME window [0, 3600) restores recovery info and finishes
  // key_2 without double-spending the single budget unit.
  ASSERT_TRUE(
      this->CreateSession(program, kms_state,
                          /*blob_ids=*/{PrivacyUnitEntry(0, 3600, "user_1")},
                          /*file_id_to_filepath=*/{}, constraints,
                          /*extra_decryption_keys=*/{PrivacyIdKeyPair().second})
          .ok());
  session_request.Clear();
  session_request.mutable_finalize();
  ASSERT_TRUE(this->stream_->Write(session_request));
  session_response.Clear();
  ASSERT_TRUE(this->stream_->Read(&session_response));
  ASSERT_TRUE(session_response.has_finalize());

  auto released_data = this->fake_data_read_write_service_.GetReleasedData();
  ASSERT_EQ(released_data["key_2"], "value_2");
}

}  // namespace

}  // namespace confidential_federated_compute::program_executor_tee
