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
#include "containers/fns/fn.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "containers/common/io/any_bundle.h"
#include "containers/fns/testing/mock_fn.h"
#include "containers/session.h"
#include "containers/testing/mocks.h"
#include "fcp/protos/confidentialcompute/blob_header.pb.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "gmock/gmock.h"
#include "google/protobuf/any.pb.h"
#include "gtest/gtest.h"

namespace confidential_federated_compute::fns {
namespace {

using ::absl_testing::IsOk;
using ::fcp::confidentialcompute::AssociatedMetadata;
using ::fcp::confidentialcompute::BlobHeader;
using ::fcp::confidentialcompute::BlobMetadata;
using ::fcp::confidentialcompute::CommitRequest;
using ::fcp::confidentialcompute::CommitResponse;
using ::fcp::confidentialcompute::ConfigureRequest;
using ::fcp::confidentialcompute::ConfigureResponse;
using ::fcp::confidentialcompute::EncryptedAssociatedMetadata;
using ::fcp::confidentialcompute::FinalizeRequest;
using ::fcp::confidentialcompute::ProtectedMetadata;
using ::fcp::confidentialcompute::ReadResponse;
using ::fcp::confidentialcompute::WriteFinishedResponse;
using ::fcp::confidentialcompute::WriteRequest;
using ::google::protobuf::Any;
using ::testing::_;
using ::testing::DoAll;
using ::testing::Return;
using ::testing::SaveArg;
using ::testing::StrictMock;

// Like SaveArg<k>, but unpacks the AssociatedMetadata packed into the Any
// argument passed to Session::Context::EmitEncrypted.
template <size_t k>
auto SaveAssociatedMetadataArg(AssociatedMetadata* metadata) {
  return testing::WithArg<k>(
      [metadata](const Any& any) { EXPECT_TRUE(any.UnpackTo(metadata)); });
}

AssociatedMetadata CreateMetadata(const std::string& blob_id,
                                  const std::string& key_id) {
  BlobHeader header;
  header.set_blob_id(blob_id);
  header.set_key_id(key_id);
  AssociatedMetadata metadata;
  metadata.add_metadata()->PackFrom(header);
  return metadata;
}

class FnTest : public testing::Test {
 protected:
  StrictMock<MockContext> mock_context_;
};

TEST_F(FnTest, UnpackAssociatedMetadataMatches) {
  BlobHeader header;
  header.set_blob_id("test_blob");
  header.set_key_id("test_key");
  AssociatedMetadata metadata;
  metadata.add_metadata()->PackFrom(header);
  Fn::FnContext fn_context(mock_context_, std::move(metadata));

  BlobHeader unpacked;
  ASSERT_TRUE(fn_context.associated_metadata().Unpack(&unpacked));
  EXPECT_EQ(unpacked.blob_id(), "test_blob");
  EXPECT_EQ(unpacked.key_id(), "test_key");
}

TEST_F(FnTest, UnpackAssociatedMetadataNotFound) {
  AssociatedMetadata metadata;
  Fn::FnContext fn_context(mock_context_, std::move(metadata));
  BlobHeader unpacked;
  EXPECT_FALSE(fn_context.associated_metadata().Unpack(&unpacked));
}

TEST_F(FnTest, PackAssociatedMetadataNewEntry) {
  AssociatedMetadata metadata;
  Fn::FnContext fn_context(mock_context_, std::move(metadata));
  BlobHeader header;
  header.set_blob_id("new_blob");
  fn_context.associated_metadata().Pack(header);

  BlobHeader unpacked;
  ASSERT_TRUE(fn_context.associated_metadata().Unpack(&unpacked));
  EXPECT_EQ(unpacked.blob_id(), "new_blob");
}

TEST_F(FnTest, PackAssociatedMetadataOverwritesExistingEntry) {
  AssociatedMetadata metadata = CreateMetadata("blob_id_1", "key_id_1");
  Fn::FnContext fn_context(mock_context_, std::move(metadata));
  BlobHeader new_header;
  new_header.set_blob_id("blob_id_2");
  new_header.set_key_id("key_id_2");
  fn_context.associated_metadata().Pack(new_header);

  BlobHeader unpacked;
  ASSERT_TRUE(fn_context.associated_metadata().Unpack(&unpacked));
  EXPECT_EQ(unpacked.blob_id(), "blob_id_2");
  EXPECT_EQ(unpacked.key_id(), "key_id_2");
}

TEST_F(FnTest, RemoveAssociatedMetadataExplicitType) {
  AssociatedMetadata metadata = CreateMetadata("blob_id", "key_id");
  Fn::FnContext fn_context(mock_context_, std::move(metadata));
  fn_context.associated_metadata().Remove<BlobHeader>();
  BlobHeader unpacked;
  EXPECT_FALSE(fn_context.associated_metadata().Unpack(&unpacked));
}

TEST_F(FnTest, RemoveAssociatedMetadataWithObject) {
  AssociatedMetadata metadata = CreateMetadata("blob_id", "key_id");
  Fn::FnContext fn_context(mock_context_, std::move(metadata));
  fn_context.associated_metadata().Remove(BlobHeader{});
  BlobHeader unpacked;
  EXPECT_FALSE(fn_context.associated_metadata().Unpack(&unpacked));
}

TEST_F(FnTest, ClearAssociatedMetadata) {
  AssociatedMetadata metadata = CreateMetadata("blob_id", "key_id");
  Fn::FnContext fn_context(mock_context_, std::move(metadata));
  fn_context.associated_metadata().Clear();
  BlobHeader unpacked;
  EXPECT_FALSE(fn_context.associated_metadata().Unpack(&unpacked));
}

TEST_F(FnTest, EmitEncryptedPassesMetadata) {
  AssociatedMetadata metadata = CreateMetadata("blob_id", "key_id");
  Fn::FnContext fn_context(mock_context_, std::move(metadata));
  Session::KV emitted_kv;
  AssociatedMetadata emitted_metadata;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _, _))
      .WillOnce(DoAll(SaveArg<1>(&emitted_kv),
                      SaveAssociatedMetadataArg<2>(&emitted_metadata),
                      Return(true)));

  Session::KV output;
  output.data = "output_data";
  EXPECT_TRUE(fn_context.EmitEncrypted(0, std::move(output)));
  EXPECT_EQ(emitted_kv.data, "output_data");
  ASSERT_EQ(emitted_metadata.metadata_size(), 1);
  BlobHeader unpacked;
  EXPECT_TRUE(emitted_metadata.metadata(0).UnpackTo(&unpacked));
  EXPECT_EQ(unpacked.blob_id(), "blob_id");
}

TEST_F(FnTest, EmitEncryptedPassesModifiedMetadata) {
  AssociatedMetadata input_metadata =
      CreateMetadata("input_blob_id", "input_key_id");
  Fn::FnContext fn_context(mock_context_, std::move(input_metadata));
  BlobHeader replacement;
  replacement.set_blob_id("replacement_blob_id");
  fn_context.associated_metadata().Pack(replacement);
  AssociatedMetadata emitted_metadata;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _, _))
      .WillOnce(
          DoAll(SaveAssociatedMetadataArg<2>(&emitted_metadata), Return(true)));

  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
  ASSERT_EQ(emitted_metadata.metadata_size(), 1);
  BlobHeader unpacked;
  EXPECT_TRUE(emitted_metadata.metadata(0).UnpackTo(&unpacked));
  EXPECT_EQ(unpacked.blob_id(), "replacement_blob_id");
}

TEST_F(FnTest, EmitEncryptedWithoutMetadataUsesBlobHeaderPath) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata());
  Session::KV emitted_kv;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _))
      .WillOnce(DoAll(SaveArg<1>(&emitted_kv), Return(true)));

  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
  EXPECT_EQ(emitted_kv.data, "output_data");
}

TEST_F(FnTest, EmitEncryptedAfterClearMetadataUsesBlobHeaderPath) {
  Fn::FnContext fn_context(mock_context_, CreateMetadata("blob_id", "key_id"));
  fn_context.associated_metadata().Clear();
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _)).WillOnce(Return(true));

  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
}

// Returns a fake result of encrypting `plaintext` with the reencryption key at
// `key_index`, in place of real encryption by the session context.
Session::Context::EncryptedResult FakeEncrypt(int key_index,
                                              absl::string_view plaintext) {
  Session::Context::EncryptedResult result;
  result.ciphertext = absl::StrCat("encrypted_", key_index, "_", plaintext);
  result.metadata.mutable_hpke_plus_aead_data()->set_key_id(
      absl::StrCat("key_", key_index));
  return result;
}

// Returns the EncryptedAssociatedMetadata in `metadata`, failing the test if
// there isn't exactly one.
EncryptedAssociatedMetadata GetEncryptedAssociatedMetadata(
    const AssociatedMetadata& metadata) {
  std::vector<EncryptedAssociatedMetadata> found;
  for (const Any& entry : metadata.metadata()) {
    EncryptedAssociatedMetadata encrypted;
    if (entry.UnpackTo(&encrypted)) found.push_back(std::move(encrypted));
  }
  EXPECT_EQ(found.size(), 1);
  return found.empty() ? EncryptedAssociatedMetadata() : found[0];
}

TEST_F(FnTest, EmitEncryptedAttachesEncryptedAssociatedMetadata) {
  Fn::FnContext fn_context(mock_context_, CreateMetadata("blob_id", "key_id"));
  BlobHeader secret;
  secret.set_blob_id("secret");
  fn_context.encrypted_associated_metadata(1).Pack(secret);
  EXPECT_CALL(mock_context_, EncryptIntermediate(1, secret.SerializeAsString()))
      .WillOnce(&FakeEncrypt);
  AssociatedMetadata emitted_metadata;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _, _))
      .WillOnce(
          DoAll(SaveAssociatedMetadataArg<2>(&emitted_metadata), Return(true)));

  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));

  // The plaintext associated metadata is kept, and the encrypted message is
  // added in an EncryptedAssociatedMetadata.
  ASSERT_EQ(emitted_metadata.metadata_size(), 2);
  BlobHeader header;
  ASSERT_TRUE(emitted_metadata.metadata(0).UnpackTo(&header));
  EXPECT_EQ(header.blob_id(), "blob_id");
  EncryptedAssociatedMetadata encrypted =
      GetEncryptedAssociatedMetadata(emitted_metadata);
  ASSERT_EQ(encrypted.entries_size(), 1);
  EXPECT_EQ(encrypted.entries(0).type_url(),
            "type.googleapis.com/fcp.confidentialcompute.BlobHeader");
  EXPECT_EQ(encrypted.entries(0).ciphertext(),
            absl::StrCat("encrypted_1_", secret.SerializeAsString()));
  EXPECT_EQ(encrypted.entries(0).metadata().hpke_plus_aead_data().key_id(),
            "key_1");
}

TEST_F(FnTest, EmitEncryptedWithOnlyEncryptedAssociatedMetadata) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata());
  BlobHeader secret;
  secret.set_blob_id("secret");
  fn_context.encrypted_associated_metadata(2).Pack(secret);
  EXPECT_CALL(mock_context_, EncryptIntermediate(2, _)).WillOnce(&FakeEncrypt);
  AssociatedMetadata emitted_metadata;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _, _))
      .WillOnce(
          DoAll(SaveAssociatedMetadataArg<2>(&emitted_metadata), Return(true)));

  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
  ASSERT_EQ(emitted_metadata.metadata_size(), 1);
  EXPECT_EQ(GetEncryptedAssociatedMetadata(emitted_metadata).entries_size(), 1);
}

TEST_F(FnTest, EmitEncryptedEncryptsEachKeysMessages) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata());
  BlobHeader header;
  header.set_blob_id("header");
  BlobMetadata blob_metadata;
  blob_metadata.set_total_size_bytes(7);
  fn_context.encrypted_associated_metadata(1).Pack(header);
  fn_context.encrypted_associated_metadata(2).Pack(blob_metadata);
  fn_context.encrypted_associated_metadata(2).Pack(header);
  EXPECT_CALL(mock_context_, EncryptIntermediate(_, _))
      .Times(3)
      .WillRepeatedly(&FakeEncrypt);
  AssociatedMetadata emitted_metadata;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _, _))
      .WillOnce(
          DoAll(SaveAssociatedMetadataArg<2>(&emitted_metadata), Return(true)));

  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
  EncryptedAssociatedMetadata encrypted =
      GetEncryptedAssociatedMetadata(emitted_metadata);
  ASSERT_EQ(encrypted.entries_size(), 3);
  EXPECT_EQ(encrypted.entries(0).metadata().hpke_plus_aead_data().key_id(),
            "key_1");
  EXPECT_EQ(encrypted.entries(1).metadata().hpke_plus_aead_data().key_id(),
            "key_2");
  EXPECT_EQ(encrypted.entries(1).type_url(),
            "type.googleapis.com/fcp.confidentialcompute.BlobMetadata");
  EXPECT_EQ(encrypted.entries(2).metadata().hpke_plus_aead_data().key_id(),
            "key_2");
  EXPECT_EQ(encrypted.entries(2).type_url(),
            "type.googleapis.com/fcp.confidentialcompute.BlobHeader");
}

TEST_F(FnTest, EmitEncryptedEncryptsMessagesAfreshForEachBlob) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata());
  BlobHeader first;
  first.set_blob_id("first");
  fn_context.encrypted_associated_metadata(1).Pack(first);
  BlobHeader second;
  second.set_blob_id("second");
  EXPECT_CALL(mock_context_, EncryptIntermediate(1, first.SerializeAsString()))
      .Times(2)
      .WillRepeatedly(&FakeEncrypt);
  EXPECT_CALL(mock_context_, EncryptIntermediate(1, second.SerializeAsString()))
      .WillOnce(&FakeEncrypt);
  std::vector<AssociatedMetadata> emitted_metadata(3);
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _, _))
      .WillOnce(DoAll(SaveAssociatedMetadataArg<2>(&emitted_metadata[0]),
                      Return(true)))
      .WillOnce(DoAll(SaveAssociatedMetadataArg<2>(&emitted_metadata[1]),
                      Return(true)))
      .WillOnce(DoAll(SaveAssociatedMetadataArg<2>(&emitted_metadata[2]),
                      Return(true)));

  // The same message is encrypted for each blob it's attached to, and later
  // blobs get the current staged message.
  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_1")));
  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_2")));
  fn_context.encrypted_associated_metadata(1).Pack(second);
  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_3")));
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(
        GetEncryptedAssociatedMetadata(emitted_metadata[i]).entries_size(), 1);
  }
  EXPECT_EQ(GetEncryptedAssociatedMetadata(emitted_metadata[2])
                .entries(0)
                .ciphertext(),
            absl::StrCat("encrypted_1_", second.SerializeAsString()));
}

TEST_F(FnTest, EmitEncryptedReplacesInputEncryptedAssociatedMetadata) {
  AssociatedMetadata input_metadata;
  EncryptedAssociatedMetadata input_encrypted;
  input_encrypted.add_entries()->set_ciphertext("input_ciphertext");
  input_metadata.add_metadata()->PackFrom(input_encrypted);
  Fn::FnContext fn_context(mock_context_, std::move(input_metadata));
  fn_context.encrypted_associated_metadata(1).Pack(BlobHeader());
  EXPECT_CALL(mock_context_, EncryptIntermediate(1, _)).WillOnce(&FakeEncrypt);
  AssociatedMetadata emitted_metadata;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _, _))
      .WillOnce(
          DoAll(SaveAssociatedMetadataArg<2>(&emitted_metadata), Return(true)));

  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
  EncryptedAssociatedMetadata encrypted =
      GetEncryptedAssociatedMetadata(emitted_metadata);
  ASSERT_EQ(encrypted.entries_size(), 1);
  EXPECT_EQ(encrypted.entries(0).ciphertext(), "encrypted_1_");
}

TEST_F(FnTest, EmitEncryptedDropsInputEncryptedAssociatedMetadata) {
  AssociatedMetadata input_metadata = CreateMetadata("blob_id", "key_id");
  EncryptedAssociatedMetadata input_encrypted;
  input_encrypted.add_entries()->set_ciphertext("input_ciphertext");
  input_metadata.add_metadata()->PackFrom(input_encrypted);
  Fn::FnContext fn_context(mock_context_, std::move(input_metadata));
  AssociatedMetadata emitted_metadata;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _, _))
      .WillOnce(
          DoAll(SaveAssociatedMetadataArg<2>(&emitted_metadata), Return(true)));

  // Nothing is staged, but the input's EncryptedAssociatedMetadata still isn't
  // passed through; the rest of the input's metadata is.
  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
  ASSERT_EQ(emitted_metadata.metadata_size(), 1);
  BlobHeader header;
  ASSERT_TRUE(emitted_metadata.metadata(0).UnpackTo(&header));
  EXPECT_EQ(header.blob_id(), "blob_id");
}

TEST_F(FnTest, EmitEncryptedWithOnlyInputEncryptedAssociatedMetadata) {
  AssociatedMetadata input_metadata;
  input_metadata.add_metadata()->PackFrom(EncryptedAssociatedMetadata());
  Fn::FnContext fn_context(mock_context_, std::move(input_metadata));
  // Without the input's EncryptedAssociatedMetadata there's no associated
  // metadata left, so the blob is emitted without any.
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _)).WillOnce(Return(true));

  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
}

TEST_F(FnTest, EmitEncryptedFailsIfEncryptedAssociatedMetadataFails) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata());
  fn_context.encrypted_associated_metadata(1).Pack(BlobHeader());
  // E.g. the policy doesn't provide the key. Nothing is emitted (the
  // StrictMock fails on any EmitEncrypted call).
  EXPECT_CALL(mock_context_, EncryptIntermediate(1, _))
      .WillOnce(
          Return(absl::InvalidArgumentError("Invalid reencryption index 1")));

  EXPECT_FALSE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
}

TEST_F(FnTest, EmitEncryptedAfterClearEncryptedAssociatedMetadata) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata());
  fn_context.encrypted_associated_metadata(1).Pack(BlobHeader());
  fn_context.encrypted_associated_metadata(1).Clear();
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _)).WillOnce(Return(true));

  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
}

TEST_F(FnTest, EmitUnencryptedDoesNotIncludeMetadata) {
  AssociatedMetadata metadata = CreateMetadata("blob_id", "key_id");
  Fn::FnContext fn_context(mock_context_, std::move(metadata));
  Session::KV emitted_kv;
  EXPECT_CALL(mock_context_, EmitUnencrypted(_))
      .WillOnce(DoAll(SaveArg<0>(&emitted_kv), Return(true)));

  Session::KV output;
  output.data = "output_data";
  EXPECT_TRUE(fn_context.EmitUnencrypted(std::move(output)));
  EXPECT_EQ(emitted_kv.data, "output_data");
}

TEST_F(FnTest, EmitReleasableWithMetadata) {
  AssociatedMetadata metadata = CreateMetadata("blob_id", "key_id");
  Fn::FnContext fn_context(mock_context_, std::move(metadata));

  Session::KV emitted_kv;
  EXPECT_CALL(mock_context_, EmitReleasable(0, _, _, _, _))
      .WillOnce(DoAll(SaveArg<1>(&emitted_kv),
                      testing::SetArgReferee<4>("test_release_token"),
                      Return(true)));
  Session::KV output;
  output.data = "output_data";
  EXPECT_TRUE(
      fn_context.EmitReleasable(0, std::move(output), std::nullopt, "dst"));
  EXPECT_EQ(emitted_kv.data, "output_data");
}

TEST_F(FnTest, MultipleEmissionsGetSameMetadata) {
  AssociatedMetadata metadata = CreateMetadata("blob_id", "key_id");
  Fn::FnContext fn_context(mock_context_, std::move(metadata));
  AssociatedMetadata emitted_metadata1;
  AssociatedMetadata emitted_metadata2;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _, _))
      .WillOnce(
          DoAll(SaveAssociatedMetadataArg<2>(&emitted_metadata1), Return(true)))
      .WillOnce(DoAll(SaveAssociatedMetadataArg<2>(&emitted_metadata2),
                      Return(true)));
  Session::KV output1;
  output1.data = "data1";
  EXPECT_TRUE(fn_context.EmitEncrypted(0, std::move(output1)));
  Session::KV output2;
  output2.data = "data2";
  EXPECT_TRUE(fn_context.EmitEncrypted(0, std::move(output2)));

  // Both emissions should have the same metadata.
  ASSERT_EQ(emitted_metadata1.metadata_size(), 1);
  ASSERT_EQ(emitted_metadata2.metadata_size(), 1);
  BlobHeader h1, h2;
  EXPECT_TRUE(emitted_metadata1.metadata(0).UnpackTo(&h1));
  EXPECT_TRUE(emitted_metadata2.metadata(0).UnpackTo(&h2));
  EXPECT_EQ(h1.blob_id(), "blob_id");
  EXPECT_EQ(h2.blob_id(), "blob_id");
}

TEST_F(FnTest, EmitReleasableReleaseTokenAlreadySet) {
  AssociatedMetadata metadata = CreateMetadata("blob_id", "key_id");
  Fn::FnContext fn_context(mock_context_, std::move(metadata));

  EXPECT_CALL(mock_context_, EmitReleasable(0, _, _, _, _))
      .WillOnce(
          DoAll(testing::SetArgReferee<4>("test_release_token"), Return(true)));
  Session::KV output1;
  output1.data = "output_data_1";
  EXPECT_TRUE(
      fn_context.EmitReleasable(0, std::move(output1), std::nullopt, "dst"));

  Session::KV output2;
  output2.data = "output_data_2";
  EXPECT_FALSE(
      fn_context.EmitReleasable(0, std::move(output2), std::nullopt, "dst"));
}

TEST_F(FnTest, FinalizeReturnsReleaseToken) {
  MockFn session;
  EXPECT_CALL(session, FinalizeReplica(_, _))
      .WillOnce([](Any, Fn::FnContext& ctx) -> absl::Status {
        Session::KV kv;
        kv.data = "released_data";
        ctx.EmitReleasable(0, std::move(kv), std::nullopt, "dst");
        return absl::OkStatus();
      });
  EXPECT_CALL(mock_context_, EmitReleasable(0, _, _, _, _))
      .WillOnce(
          DoAll(testing::SetArgReferee<4>("my_release_token"), Return(true)));

  FinalizeRequest finalize_request;
  BlobMetadata blob_metadata;
  auto finalize_result =
      session.Finalize(finalize_request, blob_metadata, mock_context_);
  ASSERT_THAT(finalize_result, IsOk());
  EXPECT_EQ(finalize_result->release_token(), "my_release_token");
}

TEST_F(FnTest, IncrementCounter) {
  EXPECT_CALL(mock_context_, GetCounters())
      .WillRepeatedly(testing::ReturnRef(mock_context_.counters_));

  AssociatedMetadata metadata;
  Fn::FnContext fn_context(mock_context_, std::move(metadata));

  fn_context.IncrementCounter("counter_a");
  fn_context.IncrementCounter("counter_a");
  fn_context.IncrementCounter("counter_a");
  fn_context.IncrementCounter("counter_b");
  fn_context.IncrementCounter("counter_b");

  EXPECT_EQ(mock_context_.counters_["counter_a"], 3);
  EXPECT_EQ(mock_context_.counters_["counter_b"], 2);
}

TEST_F(FnTest, IncrementCounterByAmount) {
  EXPECT_CALL(mock_context_, GetCounters())
      .WillRepeatedly(testing::ReturnRef(mock_context_.counters_));

  AssociatedMetadata metadata;
  Fn::FnContext fn_context(mock_context_, std::move(metadata));

  fn_context.IncrementCounterBy("my_counter_a", 10);
  fn_context.IncrementCounterBy("my_counter_a", 20);
  fn_context.IncrementCounterBy("my_counter_b", 5);
  fn_context.IncrementCounterBy("my_counter_b", 10);

  EXPECT_EQ(mock_context_.counters_["my_counter_a"], 30);
  EXPECT_EQ(mock_context_.counters_["my_counter_b"], 15);
}

ProtectedMetadata CreateProtectedMetadata(const std::string& blob_id) {
  BlobHeader header;
  header.set_blob_id(blob_id);
  ProtectedMetadata metadata;
  metadata.add_metadata()->PackFrom(header);
  return metadata;
}

TEST_F(FnTest, ProtectedMetadataAccessors) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata(),
                           CreateProtectedMetadata("protected_blob"));

  BlobHeader unpacked;
  ASSERT_TRUE(fn_context.protected_metadata().Unpack(&unpacked));
  EXPECT_EQ(unpacked.blob_id(), "protected_blob");
  // Protected and associated metadata are independent.
  EXPECT_FALSE(fn_context.associated_metadata().Unpack(&unpacked));

  BlobHeader replacement;
  replacement.set_blob_id("replacement");
  fn_context.protected_metadata().Pack(replacement);
  ASSERT_TRUE(fn_context.protected_metadata().Unpack(&unpacked));
  EXPECT_EQ(unpacked.blob_id(), "replacement");

  fn_context.protected_metadata().Remove<BlobHeader>();
  EXPECT_FALSE(fn_context.protected_metadata().Unpack(&unpacked));

  fn_context.protected_metadata().Pack(replacement);
  fn_context.protected_metadata().Clear();
  EXPECT_FALSE(fn_context.protected_metadata().Unpack(&unpacked));
}

TEST_F(FnTest, SetAssociatedMetadataReplacesAllEntries) {
  Fn::FnContext fn_context(mock_context_, CreateMetadata("old_blob", "old_key"),
                           CreateProtectedMetadata("old_protected_blob"));

  fn_context.associated_metadata().Set(CreateMetadata("new_blob", "new_key"));
  BlobHeader unpacked;
  ASSERT_TRUE(fn_context.associated_metadata().Unpack(&unpacked));
  EXPECT_EQ(unpacked.blob_id(), "new_blob");

  fn_context.protected_metadata().Set(
      CreateProtectedMetadata("new_protected_blob"));
  ASSERT_TRUE(fn_context.protected_metadata().Unpack(&unpacked));
  EXPECT_EQ(unpacked.blob_id(), "new_protected_blob");

  fn_context.associated_metadata().Set(AssociatedMetadata());
  EXPECT_FALSE(fn_context.associated_metadata().Unpack(&unpacked));
  fn_context.protected_metadata().Set(ProtectedMetadata());
  EXPECT_FALSE(fn_context.protected_metadata().Unpack(&unpacked));
}

// Unbundles the protected metadata from an emitted KV's data.
ProtectedMetadata UnbundleEmitted(Session::KV& kv) {
  ProtectedMetadata metadata;
  absl::Cord data(kv.data);
  EXPECT_TRUE(UnbundleAny(metadata, data));
  kv.data = std::string(data);
  return metadata;
}

std::string BlobIdOf(const ProtectedMetadata& metadata) {
  BlobHeader header;
  EXPECT_EQ(metadata.metadata_size(), 1);
  EXPECT_TRUE(metadata.metadata(0).UnpackTo(&header));
  return header.blob_id();
}

WriteRequest CreateEncryptedWriteRequest() {
  WriteRequest request;
  request.mutable_first_request_metadata()->mutable_hpke_plus_aead_data();
  return request;
}

TEST_F(FnTest, EmitEncryptedBundlesProtectedMetadata) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata(),
                           CreateProtectedMetadata("protected_blob"));
  Session::KV emitted_kv;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _))
      .WillOnce(DoAll(SaveArg<1>(&emitted_kv), Return(true)));

  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
  // The metadata is bundled into the data.
  EXPECT_EQ(BlobIdOf(UnbundleEmitted(emitted_kv)), "protected_blob");
  EXPECT_EQ(emitted_kv.data, "output_data");
}

TEST_F(FnTest, EmitEncryptedUsesCurrentContextProtectedMetadata) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata(),
                           CreateProtectedMetadata("first_blob"));
  Session::KV first_kv;
  Session::KV second_kv;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _))
      .WillOnce(DoAll(SaveArg<1>(&first_kv), Return(true)))
      .WillOnce(DoAll(SaveArg<1>(&second_kv), Return(true)));

  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("first")));
  BlobHeader second_header;
  second_header.set_blob_id("second_blob");
  fn_context.protected_metadata().Pack(second_header);
  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("second")));

  EXPECT_EQ(BlobIdOf(UnbundleEmitted(first_kv)), "first_blob");
  EXPECT_EQ(first_kv.data, "first");
  EXPECT_EQ(BlobIdOf(UnbundleEmitted(second_kv)), "second_blob");
  EXPECT_EQ(second_kv.data, "second");
}

TEST_F(FnTest, EmitEncryptedAfterClearProtectedMetadataIsNotBundled) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata(),
                           CreateProtectedMetadata("context_blob"));
  Session::KV emitted_kv;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _))
      .WillOnce(DoAll(SaveArg<1>(&emitted_kv), Return(true)));

  fn_context.protected_metadata().Clear();
  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
  // Not bundled.
  EXPECT_EQ(emitted_kv.data, "output_data");
}

TEST_F(FnTest, EmitEncryptedWithoutProtectedMetadataIsNotBundled) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata());
  Session::KV emitted_kv;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _))
      .WillOnce(DoAll(SaveArg<1>(&emitted_kv), Return(true)));

  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));
  EXPECT_EQ(emitted_kv.data, "output_data");
}

TEST_F(FnTest, EmitUnencryptedDoesNotIncludeProtectedMetadata) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata(),
                           CreateProtectedMetadata("protected_blob"));
  Session::KV emitted_kv;
  EXPECT_CALL(mock_context_, EmitUnencrypted(_))
      .WillOnce(DoAll(SaveArg<0>(&emitted_kv), Return(true)));

  EXPECT_TRUE(fn_context.EmitUnencrypted(Session::KV("output_data")));
  EXPECT_EQ(emitted_kv.data, "output_data");
}

TEST_F(FnTest, WriteUnbundlesProtectedMetadataFromEncryptedInput) {
  MockFn session;
  ProtectedMetadata received;
  EXPECT_CALL(session, Write(_, "payload", _, _))
      .WillOnce(DoAll(SaveArg<2>(&received), Return(WriteFinishedResponse())));

  std::string bundle(BundleAny(CreateProtectedMetadata("protected_blob"),
                               absl::Cord("payload")));
  Session& base = session;
  EXPECT_THAT(base.Write(CreateEncryptedWriteRequest(), bundle, mock_context_),
              IsOk());
  EXPECT_EQ(BlobIdOf(received), "protected_blob");
}

TEST_F(FnTest, WriteForwardsLegacyEncryptedInputUnchanged) {
  MockFn session;
  ProtectedMetadata received = CreateProtectedMetadata("should_be_cleared");
  EXPECT_CALL(session, Write(_, "data", _, _))
      .WillOnce(DoAll(SaveArg<2>(&received), Return(WriteFinishedResponse())));

  Session& base = session;
  EXPECT_THAT(base.Write(CreateEncryptedWriteRequest(), "data", mock_context_),
              IsOk());
  EXPECT_EQ(received.metadata_size(), 0);
}

TEST_F(FnTest, WriteForwardsOtherBundleTypeUnchanged) {
  MockFn session;
  BlobHeader other;
  other.set_blob_id("not protected metadata");
  std::string bundle(BundleAny(other, absl::Cord("payload")));
  ProtectedMetadata received = CreateProtectedMetadata("should_be_cleared");
  EXPECT_CALL(session, Write(_, bundle, _, _))
      .WillOnce(DoAll(SaveArg<2>(&received), Return(WriteFinishedResponse())));

  Session& base = session;
  EXPECT_THAT(base.Write(CreateEncryptedWriteRequest(), bundle, mock_context_),
              IsOk());
  EXPECT_EQ(received.metadata_size(), 0);
}

TEST_F(FnTest, WriteDoesNotUnbundleUnencryptedInput) {
  MockFn session;
  std::string bundle(BundleAny(CreateProtectedMetadata("protected_blob"),
                               absl::Cord("payload")));
  ProtectedMetadata received = CreateProtectedMetadata("should_be_cleared");
  EXPECT_CALL(session, Write(_, bundle, _, _))
      .WillOnce(DoAll(SaveArg<2>(&received), Return(WriteFinishedResponse())));

  Session& base = session;
  EXPECT_THAT(base.Write(WriteRequest(), bundle, mock_context_), IsOk());
  EXPECT_EQ(received.metadata_size(), 0);
}

TEST_F(FnTest, EmitEncryptedThenWriteRoundTrip) {
  Fn::FnContext fn_context(mock_context_, AssociatedMetadata(),
                           CreateProtectedMetadata("protected_blob"));
  Session::KV emitted_kv;
  EXPECT_CALL(mock_context_, EmitEncrypted(0, _))
      .WillOnce(DoAll(SaveArg<1>(&emitted_kv), Return(true)));
  EXPECT_TRUE(fn_context.EmitEncrypted(0, Session::KV("output_data")));

  MockFn session;
  ProtectedMetadata received;
  EXPECT_CALL(session, Write(_, "output_data", _, _))
      .WillOnce(DoAll(SaveArg<2>(&received), Return(WriteFinishedResponse())));
  Session& base = session;
  EXPECT_THAT(
      base.Write(CreateEncryptedWriteRequest(), emitted_kv.data, mock_context_),
      IsOk());
  EXPECT_EQ(BlobIdOf(received), "protected_blob");
}

}  // namespace
}  // namespace confidential_federated_compute::fns
