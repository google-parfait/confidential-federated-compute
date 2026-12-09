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

#include "program_executor_tee/privacy_units.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "containers/crypto.h"
#include "containers/crypto_test_utils.h"
#include "fcp/confidentialcompute/crypto.h"
#include "fcp/protos/confidentialcompute/blob_header.pb.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "fcp/protos/confidentialcompute/construct_user_session.pb.h"
#include "fcp/protos/confidentialcompute/program_executor_tee_config.pb.h"
#include "gmock/gmock.h"
#include "google/protobuf/any.pb.h"
#include "gtest/gtest.h"

namespace confidential_federated_compute::program_executor_tee {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::fcp::confidential_compute::EncryptMessageResult;
using ::fcp::confidential_compute::MessageEncryptor;
using ::fcp::confidentialcompute::AssociatedMetadata;
using ::fcp::confidentialcompute::BlobHeader;
using ::fcp::confidentialcompute::BlobMetadata;
using ::fcp::confidentialcompute::EncryptedAssociatedMetadata;
using ::fcp::confidentialcompute::PrivacyIdMetadata;
using ::fcp::confidentialcompute::PrivacyUnitInput;
using ::fcp::confidentialcompute::ProtectedMetadata;
using ::fcp::confidentialcompute::SessionTimeWindowMetadata;
using ::testing::HasSubstr;

constexpr char kKeyId[] = "enc_privacy_id_key";
constexpr uint64_t kDay = 86400;

template <typename T>
std::string TypeUrl() {
  google::protobuf::Any any;
  any.PackFrom(T());
  return any.type_url();
}

// Daily privacy units.
constexpr uint64_t kMinPrivacyUnitWindowMinutes = 24 * 60;

class PrivacyUnitsTest : public ::testing::Test {
 protected:
  PrivacyUnitsTest()
      : key_pair_(crypto_test_utils::GenerateKeyPair(kKeyId)),
        decryptor_({key_pair_.second}) {}

  // Encrypts `plaintext` the way an EncryptedAssociatedMetadata entry is
  // encrypted, with fresh randomness for each call.
  EncryptedAssociatedMetadata::Entry EncryptEntry(
      const std::string& type_url, const std::string& plaintext) {
    BlobHeader header;
    header.set_key_id(kKeyId);
    std::string associated_data = header.SerializeAsString();
    absl::StatusOr<EncryptMessageResult> encrypted =
        MessageEncryptor().Encrypt(plaintext, key_pair_.first, associated_data);
    CHECK_OK(encrypted);
    EncryptedAssociatedMetadata::Entry entry;
    entry.set_type_url(type_url);
    entry.set_ciphertext(encrypted->ciphertext);
    entry.mutable_metadata()->set_compression_type(
        BlobMetadata::COMPRESSION_TYPE_NONE);
    BlobMetadata::HpkePlusAeadMetadata* hpke =
        entry.mutable_metadata()->mutable_hpke_plus_aead_data();
    hpke->set_ciphertext_associated_data(associated_data);
    hpke->set_encrypted_symmetric_key(encrypted->encrypted_symmetric_key);
    hpke->set_encapsulated_public_key(encrypted->encapped_key);
    hpke->set_key_id(kKeyId);
    hpke->mutable_kms_symmetric_key_associated_data()
        ->mutable_associated_metadata()
        ->PackFrom(header);
    return entry;
  }

  // Encrypts `privacy_id` the way ConstructUserSession does.
  EncryptedAssociatedMetadata::Entry EncryptPrivacyId(
      const std::string& privacy_id) {
    PrivacyIdMetadata privacy_id_metadata;
    privacy_id_metadata.set_privacy_id(privacy_id);
    return EncryptEntry(TypeUrl<PrivacyIdMetadata>(),
                        privacy_id_metadata.SerializeAsString());
  }

  // Returns a serialized PrivacyUnitInput.
  std::string Entry(const EncryptedAssociatedMetadata::Entry& privacy_id,
                    uint64_t start_seconds, uint64_t end_seconds) {
    PrivacyUnitInput input;
    *input.mutable_privacy_id() = privacy_id;
    SessionTimeWindowMetadata* window = input.mutable_time_window_metadata();
    window->mutable_session_window_start()->set_seconds(start_seconds);
    window->mutable_session_window_end()->set_seconds(end_seconds);
    return input.SerializeAsString();
  }

  std::string Entry(const std::string& privacy_id, uint64_t start_seconds,
                    uint64_t end_seconds) {
    return Entry(EncryptPrivacyId(privacy_id), start_seconds, end_seconds);
  }

  absl::StatusOr<ParsedPrivacyUnits> Parse(
      const std::vector<std::string>& entries) {
    google::protobuf::RepeatedPtrField<std::string> field(entries.begin(),
                                                          entries.end());
    return ParsePrivacyUnits(field, decryptor_, kMinPrivacyUnitWindowMinutes);
  }

  std::pair<std::string, std::string> key_pair_;
  Decryptor decryptor_;
};

TEST_F(PrivacyUnitsTest, ParsesValidPrivacyUnitsAndDerivesRunWindow) {
  std::string user_1_day_1 = Entry("user_1", kDay, 2 * kDay);
  std::string user_1_day_3 = Entry("user_1", 3 * kDay, 4 * kDay);
  std::string user_2_two_days = Entry("user_2", 2 * kDay, 4 * kDay);

  absl::StatusOr<ParsedPrivacyUnits> parsed =
      Parse({user_1_day_3, user_1_day_1, user_2_two_days});

  ASSERT_THAT(parsed, IsOk()) << parsed.status();
  EXPECT_EQ(parsed->run_window.start_seconds, kDay);
  EXPECT_EQ(parsed->run_window.end_seconds, 4 * kDay);
  ASSERT_EQ(parsed->privacy_units.size(), 3);
  const PrivacyUnit& unit = parsed->privacy_units.at(user_1_day_3);
  EXPECT_EQ(unit.privacy_id, "user_1");
  EXPECT_EQ(unit.window_start_seconds, 3 * kDay);
  EXPECT_EQ(unit.window_end_seconds, 4 * kDay);
  EXPECT_EQ(parsed->privacy_units.at(user_2_two_days).privacy_id, "user_2");
}

TEST_F(PrivacyUnitsTest, RejectsNoPrivacyUnits) {
  EXPECT_THAT(Parse({}), StatusIs(absl::StatusCode::kInvalidArgument,
                                  HasSubstr("at least one privacy unit")));
}

TEST_F(PrivacyUnitsTest, RejectsEmptyWindow) {
  EXPECT_THAT(Parse({Entry("user_1", kDay, kDay)}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must start before it ends")));
}

TEST_F(PrivacyUnitsTest, RejectsWindowThatIsNotMinuteAligned) {
  EXPECT_THAT(Parse({Entry("user_1", kDay + 1, 2 * kDay)}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("minute-aligned")));
}

TEST_F(PrivacyUnitsTest, RejectsSubSecondWindow) {
  PrivacyUnitInput input;
  *input.mutable_privacy_id() = EncryptPrivacyId("user_1");
  SessionTimeWindowMetadata* window = input.mutable_time_window_metadata();
  window->mutable_session_window_start()->set_seconds(kDay);
  window->mutable_session_window_start()->set_nanos(1);
  window->mutable_session_window_end()->set_seconds(2 * kDay);
  EXPECT_THAT(Parse({input.SerializeAsString()}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("minute-aligned")));
}

TEST_F(PrivacyUnitsTest, RejectsDuplicatePrivacyUnits) {
  // Two separate encryptions of the same privacy unit.
  EXPECT_THAT(
      Parse({Entry("user_1", kDay, 2 * kDay), Entry("user_1", kDay, 2 * kDay)}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("overlapping windows")));
}

TEST_F(PrivacyUnitsTest, RejectsOverlappingWindowsOfAPrivacyId) {
  EXPECT_THAT(Parse({Entry("user_1", kDay, 2 * kDay),
                     Entry("user_1", kDay + 3600, 2 * kDay + 3600)}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("overlapping windows")));
}

TEST_F(PrivacyUnitsTest, RejectsWindowShorterThanMinAggWindow) {
  EXPECT_THAT(
      Parse({Entry("user_1", kDay, kDay + 3600)}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("shorter than min_privacy_unit_window_minutes")));
}

TEST_F(PrivacyUnitsTest, RejectsEncryptedEntryOfAnotherType) {
  PrivacyIdMetadata privacy_id_metadata;
  privacy_id_metadata.set_privacy_id("user_1");
  EXPECT_THAT(
      Parse({Entry(EncryptEntry(TypeUrl<BlobHeader>(),
                                privacy_id_metadata.SerializeAsString()),
                   kDay, 2 * kDay)}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("must be a PrivacyIdMetadata")));
}

TEST_F(PrivacyUnitsTest, RejectsMalformedPrivacyIdMetadata) {
  EXPECT_THAT(Parse({Entry(EncryptEntry(TypeUrl<PrivacyIdMetadata>(), "\xff"),
                           kDay, 2 * kDay)}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Failed to parse the privacy ID")));
}

TEST_F(PrivacyUnitsTest, RejectsUnencryptedPrivacyId) {
  PrivacyIdMetadata privacy_id_metadata;
  privacy_id_metadata.set_privacy_id("user_1");
  EncryptedAssociatedMetadata::Entry enc_privacy_id;
  enc_privacy_id.set_type_url(TypeUrl<PrivacyIdMetadata>());
  enc_privacy_id.set_ciphertext(privacy_id_metadata.SerializeAsString());
  enc_privacy_id.mutable_metadata()->mutable_unencrypted();
  EXPECT_THAT(Parse({Entry(enc_privacy_id, kDay, 2 * kDay)}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be encrypted")));
}

TEST_F(PrivacyUnitsTest, RejectsPrivacyIdEncryptedWithAnotherKey) {
  auto other_key_pair = crypto_test_utils::GenerateKeyPair(kKeyId);
  key_pair_.first = other_key_pair.first;
  EXPECT_THAT(Parse({Entry("user_1", kDay, 2 * kDay)}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Failed to decrypt")));
}

TEST_F(PrivacyUnitsTest, RejectsMalformedEntry) {
  EXPECT_THAT(Parse({"not a PrivacyUnitInput"}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Failed to parse")));
}

AssociatedMetadata MakeAssociatedMetadataWithWindow(uint64_t start_seconds,
                                                    uint64_t end_seconds) {
  AssociatedMetadata associated_metadata;
  SessionTimeWindowMetadata time_window;
  time_window.mutable_session_window_start()->set_seconds(start_seconds);
  time_window.mutable_session_window_end()->set_seconds(end_seconds);
  associated_metadata.add_metadata()->PackFrom(time_window);
  return associated_metadata;
}

ProtectedMetadata MakeProtectedMetadataWithPrivacyId(
    const std::string& privacy_id) {
  ProtectedMetadata protected_metadata;
  PrivacyIdMetadata privacy_id_metadata;
  privacy_id_metadata.set_privacy_id(privacy_id);
  protected_metadata.add_metadata()->PackFrom(privacy_id_metadata);
  return protected_metadata;
}

TEST(CheckPrivacyUnitBlobTest, AcceptsMatchingBlob) {
  PrivacyUnit unit{.privacy_id = "user_1",
                   .window_start_seconds = kDay,
                   .window_end_seconds = 2 * kDay};
  AssociatedMetadata associated_metadata =
      MakeAssociatedMetadataWithWindow(kDay, 2 * kDay);
  ProtectedMetadata protected_metadata =
      MakeProtectedMetadataWithPrivacyId("user_1");

  EXPECT_THAT(
      CheckPrivacyUnitBlob(unit, associated_metadata, protected_metadata),
      IsOk());
}

TEST(CheckPrivacyUnitBlobTest, RejectsMismatchedWindow) {
  PrivacyUnit unit{.privacy_id = "user_1",
                   .window_start_seconds = kDay,
                   .window_end_seconds = 2 * kDay};
  AssociatedMetadata associated_metadata =
      MakeAssociatedMetadataWithWindow(2 * kDay, 3 * kDay);
  ProtectedMetadata protected_metadata =
      MakeProtectedMetadataWithPrivacyId("user_1");

  EXPECT_THAT(
      CheckPrivacyUnitBlob(unit, associated_metadata, protected_metadata),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("authenticated time window")));
}

TEST(CheckPrivacyUnitBlobTest, RejectsMissingWindow) {
  PrivacyUnit unit{.privacy_id = "user_1",
                   .window_start_seconds = kDay,
                   .window_end_seconds = 2 * kDay};
  ProtectedMetadata protected_metadata =
      MakeProtectedMetadataWithPrivacyId("user_1");

  EXPECT_THAT(
      CheckPrivacyUnitBlob(unit, AssociatedMetadata(), protected_metadata),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("authenticated time window")));
}

TEST(CheckPrivacyUnitBlobTest, RejectsMismatchedPrivacyId) {
  PrivacyUnit unit{.privacy_id = "user_1",
                   .window_start_seconds = kDay,
                   .window_end_seconds = 2 * kDay};
  AssociatedMetadata associated_metadata =
      MakeAssociatedMetadataWithWindow(kDay, 2 * kDay);
  ProtectedMetadata protected_metadata =
      MakeProtectedMetadataWithPrivacyId("user_2");

  EXPECT_THAT(
      CheckPrivacyUnitBlob(unit, associated_metadata, protected_metadata),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("privacy ID of the requested blob")));
}

TEST(CheckPrivacyUnitBlobTest, RejectsMissingPrivacyId) {
  PrivacyUnit unit{.privacy_id = "user_1",
                   .window_start_seconds = kDay,
                   .window_end_seconds = 2 * kDay};
  AssociatedMetadata associated_metadata =
      MakeAssociatedMetadataWithWindow(kDay, 2 * kDay);

  EXPECT_THAT(
      CheckPrivacyUnitBlob(unit, associated_metadata, ProtectedMetadata()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("privacy ID of the requested blob")));
}

}  // namespace
}  // namespace confidential_federated_compute::program_executor_tee
