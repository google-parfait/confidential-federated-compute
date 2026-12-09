// Copyright 2026 Google LLC.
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

#include "containers/construct_user_session/construct_user_session_fn.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "containers/common/io/any_bundle.h"
#include "containers/fns/fn.h"
#include "containers/fns/fn_factory.h"
#include "containers/testing/mocks.h"
#include "fcp/confidentialcompute/constants.h"
#include "fcp/protos/confidentialcompute/blob_header.pb.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "fcp/protos/confidentialcompute/construct_user_session.pb.h"
#include "gmock/gmock.h"
#include "google/protobuf/any.pb.h"
#include "google/protobuf/util/time_util.h"
#include "gtest/gtest.h"
#include "tensorflow_federated/cc/core/impl/aggregation/core/tensor.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/federated_compute_checkpoint_builder.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/federated_compute_checkpoint_parser.h"

namespace confidential_federated_compute::construct_user_session {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::confidential_federated_compute::fns::WriteConfigurationMap;
using ::fcp::confidential_compute::kEventTimeColumnName;
using ::fcp::confidential_compute::kPrivacyIdColumnName;
using ::fcp::confidentialcompute::AssociatedMetadata;
using ::fcp::confidentialcompute::BlobHeader;
using ::fcp::confidentialcompute::CommitRequest;
using ::fcp::confidentialcompute::ConstructUserSessionInitConfig;
using ::fcp::confidentialcompute::EncryptedAssociatedMetadata;
using ::fcp::confidentialcompute::PrivacyIdMetadata;
using ::fcp::confidentialcompute::ProtectedMetadata;
using ::fcp::confidentialcompute::SessionTimeWindowMetadata;
using ::fcp::confidentialcompute::WriteFinishedResponse;
using ::fcp::confidentialcompute::WriteRequest;
using ::google::protobuf::Any;
using ::google::protobuf::Timestamp;
using ::google::protobuf::util::TimeUtil;
using ::tensorflow_federated::aggregation::
    FederatedComputeCheckpointBuilderFactory;
using ::tensorflow_federated::aggregation::
    FederatedComputeCheckpointParserFactory;
using ::tensorflow_federated::aggregation::Tensor;
using ::testing::_;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::Return;
using ::testing::StrictMock;
using ::testing::Test;
using ::testing::UnorderedElementsAre;

// Unpacks the AssociatedMetadata packed into the Any passed to
// Session::Context::EmitEncrypted.
AssociatedMetadata ToAssociatedMetadata(const google::protobuf::Any& any) {
  AssociatedMetadata metadata;
  EXPECT_TRUE(any.UnpackTo(&metadata));
  return metadata;
}

constexpr absl::string_view kQueryName = "test_query";

// Returns an absl::Time that is n hours after the Unix epoch.
absl::Time Hours(int n) { return absl::UnixEpoch() + absl::Hours(n); }

// Formats an absl::Time as an RFC3339 string for use as an event time in
// BuildCheckpoint. Pairs naturally with Hours(), e.g. EventTimeAt(Hours(12)).
std::string EventTimeAt(absl::Time t) {
  return absl::FormatTime(absl::RFC3339_full, t, absl::UTCTimeZone());
}

// Builds a serialized FederatedCompute checkpoint with the given privacy ID,
// event times, and optional extra column tensors.
std::string BuildCheckpoint(
    absl::string_view privacy_id, const std::vector<std::string>& event_times,
    absl::string_view on_device_query_name,
    const std::map<std::string, std::vector<int32_t>>& extra_int_columns = {}) {
  FederatedComputeCheckpointBuilderFactory builder_factory;
  std::unique_ptr<tensorflow_federated::aggregation::CheckpointBuilder>
      builder = builder_factory.Create();

  // Privacy ID scalar tensor.
  Tensor pid_tensor(std::string{privacy_id}, std::string{kPrivacyIdColumnName});
  CHECK_OK(builder->Add(kPrivacyIdColumnName, std::move(pid_tensor)));

  // Event time tensor.
  std::string event_time_name =
      absl::StrCat(on_device_query_name, "/", kEventTimeColumnName);
  Tensor event_tensor{std::vector<std::string>(event_times), event_time_name};
  CHECK_OK(builder->Add(event_time_name, std::move(event_tensor)));

  // Extra int32 columns.
  for (const auto& [col_name, values] : extra_int_columns) {
    std::string full_name = absl::StrCat(on_device_query_name, "/", col_name);
    Tensor col_tensor{std::vector<int32_t>(values), full_name};
    CHECK_OK(builder->Add(full_name, std::move(col_tensor)));
  }

  absl::StatusOr<absl::Cord> result = builder->Build();
  CHECK_OK(result);
  return std::string(result->Flatten());
}

// Helper to create a ConstructUserSessionInitConfig packed in an Any.
Any MakeValidConfig(
    absl::Time window_start = Hours(0), absl::Time window_end = Hours(24),
    const std::string& on_device_query_name = std::string(kQueryName),
    bool compute_enc_privacy_id = false) {
  ConstructUserSessionInitConfig config;
  *config.mutable_time_window_metadata()->mutable_session_window_start() =
      TimeUtil::NanosecondsToTimestamp(absl::ToUnixNanos(window_start));
  *config.mutable_time_window_metadata()->mutable_session_window_end() =
      TimeUtil::NanosecondsToTimestamp(absl::ToUnixNanos(window_end));
  config.set_on_device_query_name(on_device_query_name);
  config.set_compute_enc_privacy_id(compute_enc_privacy_id);
  Any any;
  any.PackFrom(config);
  return any;
}

// Helper to call Write on the Fn with a given checkpoint string and blob_id.
absl::StatusOr<WriteFinishedResponse> DoWrite(
    fns::Fn& fn, MockContext& context, const std::string& checkpoint_data,
    const std::string& blob_id = "blob_1",
    const std::string& key_id = "key_1") {
  BlobHeader header;
  header.set_blob_id(blob_id);
  header.set_key_id(key_id);

  WriteRequest write_request;
  auto* hpke = write_request.mutable_first_request_metadata()
                   ->mutable_hpke_plus_aead_data();
  hpke->set_blob_id(blob_id);
  hpke->mutable_kms_symmetric_key_associated_data()
      ->mutable_associated_metadata()
      ->set_type_url("type.googleapis.com/fcp.confidentialcompute.BlobHeader");
  hpke->mutable_kms_symmetric_key_associated_data()
      ->mutable_associated_metadata()
      ->set_value(header.SerializeAsString());
  return fn.Write(write_request, checkpoint_data, context);
}

// Returns the privacy ID from the PrivacyIdMetadata protected metadata bundled
// with an emitted session blob.
std::string GetEmittedPrivacyId(std::string data) {
  ProtectedMetadata protected_metadata;
  EXPECT_TRUE(UnbundleAny(protected_metadata, data));
  PrivacyIdMetadata privacy_id_metadata;
  EXPECT_EQ(protected_metadata.metadata_size(), 1);
  EXPECT_TRUE(protected_metadata.metadata_size() > 0 &&
              protected_metadata.metadata(0).UnpackTo(&privacy_id_metadata));
  return privacy_id_metadata.privacy_id();
}

// Parses an emitted session blob and returns its checkpoint tensors by name.
// Also verifies that the checkpoint doesn't contain a privacy ID tensor, since
// the privacy ID is carried in the protected metadata instead.
absl::flat_hash_map<std::string, Tensor> ParseCheckpoint(std::string data) {
  ProtectedMetadata protected_metadata;
  EXPECT_TRUE(UnbundleAny(protected_metadata, data));

  FederatedComputeCheckpointParserFactory parser_factory;
  auto parser = parser_factory.Create(absl::Cord(data));
  CHECK_OK(parser);
  auto tensors = (*parser)->LoadAllTensors();
  CHECK_OK(tensors);
  EXPECT_FALSE(tensors->contains(std::string(kPrivacyIdColumnName)));
  return *std::move(tensors);
}

class ConstructUserSessionFnFactoryTest : public Test {};

TEST_F(ConstructUserSessionFnFactoryTest, FailsWithUnpackableConfiguration) {
  EXPECT_THAT(CreateConstructUserSessionFnFactoryProvider(
                  Any(), Any(), WriteConfigurationMap{}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("cannot be unpacked")));
}

TEST_F(ConstructUserSessionFnFactoryTest, FailsWithMissingWindowStart) {
  ConstructUserSessionInitConfig config;
  Timestamp ts_end;
  CHECK(TimeUtil::FromString("2026-01-02T00:00:00Z", &ts_end));
  *config.mutable_time_window_metadata()->mutable_session_window_end() = ts_end;
  config.set_on_device_query_name("test_query");
  Any any;
  any.PackFrom(config);

  EXPECT_THAT(CreateConstructUserSessionFnFactoryProvider(
                  any, Any(), WriteConfigurationMap{}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("session_window_start")));
}

TEST_F(ConstructUserSessionFnFactoryTest, FailsWithMissingWindowEnd) {
  ConstructUserSessionInitConfig config;
  Timestamp ts_start;
  CHECK(TimeUtil::FromString("2026-01-01T00:00:00Z", &ts_start));
  *config.mutable_time_window_metadata()->mutable_session_window_start() =
      ts_start;
  config.set_on_device_query_name("test_query");
  Any any;
  any.PackFrom(config);

  EXPECT_THAT(CreateConstructUserSessionFnFactoryProvider(
                  any, Any(), WriteConfigurationMap{}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("session_window_end")));
}

TEST_F(ConstructUserSessionFnFactoryTest, FailsWhenWindowStartEqualsWindowEnd) {
  Any config = MakeValidConfig(Hours(5), Hours(5));
  EXPECT_THAT(CreateConstructUserSessionFnFactoryProvider(
                  config, Any(), WriteConfigurationMap{}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("strictly before")));
}

TEST_F(ConstructUserSessionFnFactoryTest, FailsWhenWindowStartAfterWindowEnd) {
  Any config = MakeValidConfig(Hours(10), Hours(5));
  EXPECT_THAT(CreateConstructUserSessionFnFactoryProvider(
                  config, Any(), WriteConfigurationMap{}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("strictly before")));
}

TEST_F(ConstructUserSessionFnFactoryTest, FailsWithEmptyOnDeviceQueryName) {
  ConstructUserSessionInitConfig config;
  Timestamp ts_start, ts_end;
  CHECK(TimeUtil::FromString("2026-01-01T00:00:00Z", &ts_start));
  CHECK(TimeUtil::FromString("2026-01-02T00:00:00Z", &ts_end));
  *config.mutable_time_window_metadata()->mutable_session_window_start() =
      ts_start;
  *config.mutable_time_window_metadata()->mutable_session_window_end() = ts_end;
  // on_device_query_name left empty.
  Any any;
  any.PackFrom(config);

  EXPECT_THAT(CreateConstructUserSessionFnFactoryProvider(
                  any, Any(), WriteConfigurationMap{}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("on_device_query_name")));
}

TEST_F(ConstructUserSessionFnFactoryTest, SuccessfulCreation) {
  Any config = MakeValidConfig();
  EXPECT_THAT(CreateConstructUserSessionFnFactoryProvider(
                  config, Any(), WriteConfigurationMap{}),
              IsOk());
}

TEST_F(ConstructUserSessionFnFactoryTest, CreateFnProducesInstances) {
  Any config = MakeValidConfig();
  auto factory = CreateConstructUserSessionFnFactoryProvider(
      config, Any(), WriteConfigurationMap{});
  ASSERT_THAT(factory, IsOk());
  EXPECT_THAT((*factory)->CreateFn(), IsOk());
  EXPECT_THAT((*factory)->CreateFn(), IsOk());
}

class ConstructUserSessionFnTest : public Test {
 protected:
  void SetUp() override {
    Any config = MakeValidConfig();
    auto factory = CreateConstructUserSessionFnFactoryProvider(
        config, Any(), WriteConfigurationMap{});
    CHECK_OK(factory);
    auto fn = (*factory)->CreateFn();
    CHECK_OK(fn);
    fn_ = *std::move(fn);
  }

  std::unique_ptr<fns::Fn> fn_;
  StrictMock<MockContext> context_;
};

TEST_F(ConstructUserSessionFnTest, SingleBlobWithInWindowRowsPassesThrough) {
  std::string checkpoint = BuildCheckpoint("user_1", {EventTimeAt(Hours(12))},
                                           kQueryName, {{"score", {42}}});

  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint, "blob_id", "key_id"), IsOk());

  // Commit should emit exactly one checkpoint that is a pass-through of the
  // input (column order in the serialized bytes may differ).
  Session::KV emitted_kv;
  AssociatedMetadata emitted_metadata;
  EXPECT_CALL(context_, EmitEncrypted(Eq(0), _, _))
      .WillOnce([&](int, Session::KV kv, google::protobuf::Any metadata) {
        emitted_kv = std::move(kv);
        emitted_metadata = ToAssociatedMetadata(metadata);
        return true;
      });

  ASSERT_THAT(fn_->Commit(CommitRequest(), context_), IsOk());

  EXPECT_EQ(GetEmittedPrivacyId(emitted_kv.data), "user_1");
  auto tensors = ParseCheckpoint(emitted_kv.data);
  EXPECT_THAT(tensors.at(absl::StrCat(kQueryName, "/score")).AsSpan<int32_t>(),
              ElementsAre(42));

  SessionTimeWindowMetadata time_window;
  ASSERT_TRUE(emitted_metadata.metadata(0).UnpackTo(&time_window));

  // Default config uses Hours(0) to Hours(24) (see MakeValidConfig).
  EXPECT_EQ(time_window.session_window_start(),
            TimeUtil::NanosecondsToTimestamp(absl::ToUnixNanos(Hours(0))));
  EXPECT_EQ(time_window.session_window_end(),
            TimeUtil::NanosecondsToTimestamp(absl::ToUnixNanos(Hours(24))));
  EXPECT_THAT(time_window.key_ids(), UnorderedElementsAre("key_id"));
}

TEST_F(ConstructUserSessionFnTest, DuplicateBlobIdIsSkipped) {
  std::string checkpoint =
      BuildCheckpoint("user_1", {EventTimeAt(Hours(12))}, kQueryName);

  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint, "blob_dup"), IsOk());
  // Write the same blob_id again — BatchDoFn buffers it; dedup happens
  // in Do() during Commit.
  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint, "blob_dup"), IsOk());

  // Only one checkpoint should be emitted. IncrementCounter() is called during
  // Do() (invoked by Commit) to increment the duplicate_blob_count.
  EXPECT_CALL(context_, GetCounters())
      .WillRepeatedly(testing::ReturnRef(context_.counters_));
  Session::KV emitted_kv;
  EXPECT_CALL(context_, EmitEncrypted(Eq(0), _, _))
      .WillOnce([&emitted_kv](int, Session::KV kv, google::protobuf::Any) {
        emitted_kv = std::move(kv);
        return true;
      });
  auto commit_result = fn_->Commit(CommitRequest(), context_);
  ASSERT_THAT(commit_result, IsOk());

  // The emitted checkpoint must contain exactly 1 row (the first write).
  auto tensors = ParseCheckpoint(emitted_kv.data);
  EXPECT_EQ(tensors.at(absl::StrCat(kQueryName, "/", kEventTimeColumnName))
                .AsSpan<absl::string_view>()
                .size(),
            1);

  // Verify the duplicate_blob_count counter was incremented.
  EXPECT_EQ(context_.counters_["duplicate_blob_count"], 1);
}

TEST_F(ConstructUserSessionFnTest, DtypeMismatchSkipsCheckpoint) {
  // user_1's first checkpoint: test_query/col with DT_INT32.
  std::string int32_checkpoint = BuildCheckpoint(
      "user_1", {EventTimeAt(Hours(12))}, kQueryName, {{"col", {10}}});

  // user_1's second checkpoint: test_query/col with DT_STRING (different
  // dtype).
  FederatedComputeCheckpointBuilderFactory builder_factory;
  auto builder = builder_factory.Create();
  Tensor pid("user_1", std::string(kPrivacyIdColumnName));
  CHECK_OK(builder->Add(kPrivacyIdColumnName, std::move(pid)));

  std::string et_name = absl::StrCat(kQueryName, "/", kEventTimeColumnName);
  Tensor et({EventTimeAt(Hours(13))}, et_name);
  CHECK_OK(builder->Add(et_name, std::move(et)));

  std::string col_name = absl::StrCat(kQueryName, "/col");
  Tensor col({"string_val"}, col_name);
  CHECK_OK(builder->Add(col_name, std::move(col)));

  auto cord = builder->Build();
  CHECK_OK(cord);
  std::string string_checkpoint(cord->Flatten());

  ASSERT_THAT(DoWrite(*fn_, context_, int32_checkpoint, "blob_1"), IsOk());
  ASSERT_THAT(DoWrite(*fn_, context_, string_checkpoint, "blob_2"), IsOk());

  EXPECT_CALL(context_, GetCounters())
      .WillOnce(testing::ReturnRef(context_.counters_));
  Session::KV emitted_kv;
  EXPECT_CALL(context_, EmitEncrypted(Eq(0), _, _))
      .WillOnce([&emitted_kv](int, Session::KV kv, google::protobuf::Any) {
        emitted_kv = std::move(kv);
        return true;
      });
  auto commit_result = fn_->Commit(CommitRequest(), context_);
  ASSERT_THAT(commit_result, IsOk());

  // We expect only the first checkpoint's row in the output.
  auto tensors = ParseCheckpoint(emitted_kv.data);
  EXPECT_EQ(tensors.at(absl::StrCat(kQueryName, "/", kEventTimeColumnName))
                .AsSpan<absl::string_view>()
                .size(),
            1);
  EXPECT_EQ(context_.counters_["checkpoint_dtype_mismatch_count"], 1);
}

TEST_F(ConstructUserSessionFnTest, AllRowsFilteredByTimeWindowDiscardsBlob) {
  // Event time is outside the [Hours(0), Hours(24)) window.
  std::string checkpoint = BuildCheckpoint("user_1", {EventTimeAt(Hours(48))},
                                           kQueryName, {{"score", {99}}});

  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint), IsOk());

  // Nothing should be emitted since all rows were filtered.
  auto commit_result = fn_->Commit(CommitRequest(), context_);
  ASSERT_THAT(commit_result, IsOk());
}

// An emitted output along with the associated metadata it was emitted with.
struct EmittedOutput {
  Session::KV kv;
  AssociatedMetadata metadata;
};

// Matches an EmittedOutput whose checkpoint has the given privacy ID, whose
// score column (kQueryName/score) satisfies the given int32 matcher, and whose
// associated SessionTimeWindowMetadata contains key IDs matching
// key_ids_matcher.
MATCHER_P3(HasCheckpointFor, privacy_id, score_matcher, key_ids_matcher,
           absl::StrCat("checkpoint for '", privacy_id, "' with scores ",
                        testing::PrintToString(score_matcher), " and key IDs ",
                        testing::PrintToString(key_ids_matcher))) {
  if (GetEmittedPrivacyId(arg.kv.data) != privacy_id) {
    return false;
  }
  auto tensors = ParseCheckpoint(arg.kv.data);
  std::string score_col = absl::StrCat(kQueryName, "/score");
  auto span = tensors.at(score_col).template AsSpan<int32_t>();
  if (!testing::ExplainMatchResult(
          score_matcher, std::vector<int32_t>(span.begin(), span.end()),
          result_listener)) {
    return false;
  }
  if (arg.metadata.metadata_size() != 1) {
    return false;
  }
  SessionTimeWindowMetadata time_window;
  if (!arg.metadata.metadata(0).UnpackTo(&time_window)) {
    return false;
  }
  return testing::ExplainMatchResult(key_ids_matcher, time_window.key_ids(),
                                     result_listener);
}

TEST_F(ConstructUserSessionFnTest, MultipleBlobsSamePrivacyIdMerged) {
  // Two checkpoints for user_A with a user_B checkpoint written in between.
  // This tests that non-consecutive checkpoints for the same privacy ID are
  // still grouped and merged correctly.
  std::string checkpoint_a1 = BuildCheckpoint(
      "user_A", {EventTimeAt(Hours(10))}, kQueryName, {{"score", {10}}});
  std::string checkpoint_b = BuildCheckpoint("user_B", {EventTimeAt(Hours(11))},
                                             kQueryName, {{"score", {99}}});
  std::string checkpoint_a2 = BuildCheckpoint(
      "user_A", {EventTimeAt(Hours(14))}, kQueryName, {{"score", {20}}});

  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint_a1, "blob_a1", "key_a1"),
              IsOk());
  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint_b, "blob_b", "key_b"), IsOk());
  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint_a2, "blob_a2", "key_a2"),
              IsOk());

  // Should emit two checkpoints total: one merged checkpoint for user_A and
  // one for user_B.
  std::vector<EmittedOutput> emitted_kvs;
  EXPECT_CALL(context_, EmitEncrypted(Eq(0), _, _))
      .Times(2)
      .WillRepeatedly([&emitted_kvs](int, Session::KV kv,
                                     google::protobuf::Any metadata) {
        emitted_kvs.push_back({std::move(kv), ToAssociatedMetadata(metadata)});
        return true;
      });

  auto commit_result = fn_->Commit(CommitRequest(), context_);
  ASSERT_THAT(commit_result, IsOk());
  ASSERT_EQ(emitted_kvs.size(), 2);

  // user_A's two non-consecutive blobs should have been merged into one
  // checkpoint with both rows and combined key IDs.
  EXPECT_THAT(emitted_kvs,
              Contains(HasCheckpointFor(
                  "user_A", testing::UnorderedElementsAre(10, 20),
                  testing::UnorderedElementsAre("key_a1", "key_a2"))));

  // user_B's single blob should be present unchanged.
  EXPECT_THAT(emitted_kvs, Contains(HasCheckpointFor("user_B", ElementsAre(99),
                                                     ElementsAre("key_b"))));
}

TEST_F(ConstructUserSessionFnTest, StateIsClearedAfterCommit) {
  std::string checkpoint =
      BuildCheckpoint("user_1", {EventTimeAt(Hours(12))}, kQueryName);

  // First round.
  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint, "blob_1"), IsOk());
  EXPECT_CALL(context_, EmitEncrypted(Eq(0), _, _)).WillOnce(Return(true));
  ASSERT_THAT(fn_->Commit(CommitRequest(), context_), IsOk());

  // Second round — same blob_id should be accepted (not treated as duplicate).
  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint, "blob_1"), IsOk());
  EXPECT_CALL(context_, EmitEncrypted(Eq(0), _, _)).WillOnce(Return(true));
  ASSERT_THAT(fn_->Commit(CommitRequest(), context_), IsOk());
}

TEST_F(ConstructUserSessionFnTest, RowsOutsideTimeWindowAreFilteredOut) {
  // Two event times: one inside [Hours(0), Hours(24)), one outside.
  std::string checkpoint = BuildCheckpoint(
      "user_1", {EventTimeAt(Hours(12)), EventTimeAt(Hours(48))}, kQueryName,
      {{"score", {10, 20}}});

  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint), IsOk());

  Session::KV emitted_kv;
  EXPECT_CALL(context_, EmitEncrypted(Eq(0), _, _))
      .WillOnce([&emitted_kv](int, Session::KV kv, google::protobuf::Any) {
        emitted_kv = std::move(kv);
        return true;
      });

  ASSERT_THAT(fn_->Commit(CommitRequest(), context_), IsOk());

  auto tensors = ParseCheckpoint(emitted_kv.data);
  std::string score_name = absl::StrCat(kQueryName, "/score");
  ASSERT_TRUE(tensors.contains(score_name));
  // Only the row with event time inside the window should survive.
  EXPECT_THAT(tensors.at(score_name).AsSpan<int32_t>(), ElementsAre(10));
}

TEST_F(ConstructUserSessionFnTest, EmptyCommitEmitsNothing) {
  // Commit without any writes.
  auto commit_result = fn_->Commit(CommitRequest(), context_);
  ASSERT_THAT(commit_result, IsOk());
  // No EmitEncrypted calls expected (StrictMock would catch any).
}

TEST_F(ConstructUserSessionFnTest, EmittedKvHasTimeWindowMetadata) {
  std::string checkpoint = BuildCheckpoint("user_1", {EventTimeAt(Hours(12))},
                                           kQueryName, {{"score", {42}}});

  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint, "blob_1", "key_1"), IsOk());

  AssociatedMetadata emitted_metadata;
  EXPECT_CALL(context_, EmitEncrypted(Eq(0), _, _))
      .WillOnce([&emitted_metadata](int, Session::KV,
                                    google::protobuf::Any metadata) {
        emitted_metadata = ToAssociatedMetadata(metadata);
        return true;
      });

  ASSERT_THAT(fn_->Commit(CommitRequest(), context_), IsOk());

  // The emitted associated metadata should contain exactly one entry.
  ASSERT_EQ(emitted_metadata.metadata_size(), 1);

  // Unpack the SessionTimeWindowMetadata and verify the window times.
  SessionTimeWindowMetadata time_window;
  ASSERT_TRUE(emitted_metadata.metadata(0).UnpackTo(&time_window));

  // Default config uses Hours(0) to Hours(24) (see MakeValidConfig).
  EXPECT_EQ(time_window.session_window_start(),
            TimeUtil::NanosecondsToTimestamp(absl::ToUnixNanos(Hours(0))));
  EXPECT_EQ(time_window.session_window_end(),
            TimeUtil::NanosecondsToTimestamp(absl::ToUnixNanos(Hours(24))));
  EXPECT_THAT(time_window.key_ids(), ElementsAre("key_1"));
}

// Returns a fake result of encrypting `plaintext`, which the tests below use in
// place of real encryption by the session context.
Session::Context::EncryptedResult FakeEncrypt(absl::string_view plaintext) {
  Session::Context::EncryptedResult result;
  result.ciphertext = absl::StrCat("encrypted_", plaintext);
  result.metadata.mutable_hpke_plus_aead_data()->set_key_id(
      "enc_privacy_id_key");
  return result;
}

// Returns the serialized PrivacyIdMetadata holding `privacy_id`.
std::string SerializedPrivacyIdMetadata(absl::string_view privacy_id) {
  PrivacyIdMetadata privacy_id_metadata;
  privacy_id_metadata.set_privacy_id(privacy_id);
  return privacy_id_metadata.SerializeAsString();
}

// Returns the single encrypted entry in the EncryptedAssociatedMetadata in
// `metadata`, failing the test if there isn't exactly one.
EncryptedAssociatedMetadata::Entry GetEncryptedPrivacyId(
    const AssociatedMetadata& metadata) {
  std::vector<EncryptedAssociatedMetadata> found;
  for (const Any& entry : metadata.metadata()) {
    EncryptedAssociatedMetadata encrypted_associated_metadata;
    if (entry.UnpackTo(&encrypted_associated_metadata)) {
      found.push_back(std::move(encrypted_associated_metadata));
    }
  }
  EXPECT_EQ(found.size(), 1);
  if (found.empty()) return EncryptedAssociatedMetadata::Entry();
  EXPECT_EQ(found[0].entries_size(), 1);
  if (found[0].entries_size() == 0) return EncryptedAssociatedMetadata::Entry();
  return found[0].entries(0);
}

class ConstructUserSessionFnWithEncPrivacyIdTest : public Test {
 protected:
  void SetUp() override {
    auto factory = CreateConstructUserSessionFnFactoryProvider(
        MakeValidConfig(Hours(0), Hours(24), std::string(kQueryName),
                        /*compute_enc_privacy_id=*/true),
        Any(), WriteConfigurationMap{});
    CHECK_OK(factory);
    auto fn = (*factory)->CreateFn();
    CHECK_OK(fn);
    fn_ = *std::move(fn);
  }

  std::unique_ptr<fns::Fn> fn_;
  StrictMock<MockContext> context_;
};

TEST_F(ConstructUserSessionFnWithEncPrivacyIdTest,
       EncryptsPrivacyIdWithSecondKeyAndAttachesIt) {
  std::string checkpoint = BuildCheckpoint("user_1", {EventTimeAt(Hours(12))},
                                           kQueryName, {{"score", {42}}});
  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint, "blob_1", "key_1"), IsOk());

  // The PrivacyIdMetadata is encrypted with the second reencryption key.
  EXPECT_CALL(context_, EncryptIntermediate(
                            Eq(1), Eq(SerializedPrivacyIdMetadata("user_1"))))
      .WillOnce(Return(FakeEncrypt(SerializedPrivacyIdMetadata("user_1"))));
  AssociatedMetadata emitted_metadata;
  EXPECT_CALL(context_, EmitEncrypted(Eq(0), _, _))
      .WillOnce([&emitted_metadata](int, Session::KV,
                                    google::protobuf::Any metadata) {
        emitted_metadata = ToAssociatedMetadata(metadata);
        return true;
      });
  ASSERT_THAT(fn_->Commit(CommitRequest(), context_), IsOk());

  // The session's associated metadata holds its time window and the encrypted
  // PrivacyIdMetadata.
  ASSERT_EQ(emitted_metadata.metadata_size(), 2);
  SessionTimeWindowMetadata time_window;
  EXPECT_TRUE(emitted_metadata.metadata(0).UnpackTo(&time_window));
  EncryptedAssociatedMetadata::Entry encrypted_privacy_id =
      GetEncryptedPrivacyId(emitted_metadata);
  EXPECT_EQ(encrypted_privacy_id.type_url(),
            "type.googleapis.com/fcp.confidentialcompute.PrivacyIdMetadata");
  EXPECT_EQ(encrypted_privacy_id.ciphertext(),
            absl::StrCat("encrypted_", SerializedPrivacyIdMetadata("user_1")));
  EXPECT_EQ(encrypted_privacy_id.metadata().hpke_plus_aead_data().key_id(),
            "enc_privacy_id_key");
}

TEST_F(ConstructUserSessionFnWithEncPrivacyIdTest,
       EachSessionGetsItsOwnPrivacyIdEncrypted) {
  std::string checkpoint_1 = BuildCheckpoint("user_1", {EventTimeAt(Hours(1))},
                                             kQueryName, {{"score", {1}}});
  std::string checkpoint_2 = BuildCheckpoint("user_2", {EventTimeAt(Hours(2))},
                                             kQueryName, {{"score", {2}}});
  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint_1, "blob_1", "key_1"), IsOk());
  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint_2, "blob_2", "key_2"), IsOk());

  EXPECT_CALL(context_, EncryptIntermediate(Eq(1), _))
      .Times(2)
      .WillRepeatedly([](int, absl::string_view plaintext) {
        return FakeEncrypt(plaintext);
      });
  std::vector<std::string> expected_ciphertexts;
  std::vector<std::string> ciphertexts;
  EXPECT_CALL(context_, EmitEncrypted(Eq(0), _, _))
      .Times(2)
      .WillRepeatedly([&](int, Session::KV kv, google::protobuf::Any metadata) {
        expected_ciphertexts.push_back(absl::StrCat(
            "encrypted_",
            SerializedPrivacyIdMetadata(GetEmittedPrivacyId(kv.data))));
        ciphertexts.push_back(
            GetEncryptedPrivacyId(ToAssociatedMetadata(metadata)).ciphertext());
        return true;
      });
  ASSERT_THAT(fn_->Commit(CommitRequest(), context_), IsOk());

  // Each session carries the encryption of the privacy ID in its own protected
  // metadata.
  EXPECT_THAT(ciphertexts, ElementsAreArray(expected_ciphertexts));
  EXPECT_THAT(
      ciphertexts,
      UnorderedElementsAre(
          absl::StrCat("encrypted_", SerializedPrivacyIdMetadata("user_1")),
          absl::StrCat("encrypted_", SerializedPrivacyIdMetadata("user_2"))));
}

TEST_F(ConstructUserSessionFnWithEncPrivacyIdTest,
       FailsIfPrivacyIdEncryptionFails) {
  std::string checkpoint = BuildCheckpoint("user_1", {EventTimeAt(Hours(12))},
                                           kQueryName, {{"score", {42}}});
  ASSERT_THAT(DoWrite(*fn_, context_, checkpoint, "blob_1", "key_1"), IsOk());

  // E.g. the policy doesn't give the container a second reencryption key. No
  // session is emitted (the StrictMock fails on any EmitEncrypted call).
  EXPECT_CALL(context_, EncryptIntermediate(Eq(1), _))
      .WillOnce(
          Return(absl::InvalidArgumentError("Invalid reencryption index 1")));

  EXPECT_THAT(fn_->Commit(CommitRequest(), context_),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Failed to emit encrypted session output")));
}

}  // namespace
}  // namespace confidential_federated_compute::construct_user_session
