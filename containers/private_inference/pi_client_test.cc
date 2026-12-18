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

#include <string>
#include <utility>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "cc/ffi/bytes_bindings.h"
#include "cc/ffi/bytes_view.h"
#include "cc/oak_session/client_session.h"
#include "cc/oak_session/config.h"
#include "cc/oak_session/oak_session_bindings.h"
#include "cc/oak_session/server_session.h"
#include "fcp/protos/confidentialcompute/private_inference.pb.h"
#include "gmock/gmock.h"
#include "google/protobuf/descriptor.h"
#include "gtest/gtest.h"
#include "src/com/google/android/as/oss/privateinference/api/private_aratea_service.pb.h"
#include "src/com/google/android/as/oss/privateinference/service/api/private_inference.pb.h"

namespace confidential_federated_compute::private_inference {
namespace {

namespace ffi_bindings = ::oak::ffi::bindings;
namespace bindings = ::oak::session::bindings;

using ::oak::session::AttestationType;
using ::oak::session::ClientSession;
using ::oak::session::HandshakeType;
using ::oak::session::SessionConfig;
using ::oak::session::SessionConfigBuilder;

constexpr absl::string_view kFakeAttesterId = "fake_attester";
constexpr absl::string_view kFakeEvent = "fake event";
constexpr absl::string_view kFakePlatform = "fake platform";

SessionConfig* TestConfigAttestedNNClient() {
  auto verifier = bindings::new_fake_attestation_verifier(
      ffi_bindings::BytesView(kFakeEvent),
      ffi_bindings::BytesView(kFakePlatform));

  return SessionConfigBuilder(AttestationType::kPeerUnidirectional,
                              HandshakeType::kNoiseNN)
      .AddPeerVerifier(kFakeAttesterId, verifier)
      .Build();
}

SessionConfig* TestConfigAttestedNNServer() {
  auto signing_key = bindings::new_random_signing_key();
  auto verifying_bytes = bindings::signing_key_verifying_key_bytes(signing_key);

  auto fake_evidence =
      bindings::new_fake_evidence(ffi_bindings::BytesView(verifying_bytes),
                                  ffi_bindings::BytesView(kFakeEvent));
  ffi_bindings::free_rust_bytes_contents(verifying_bytes);
  auto attester =
      bindings::new_simple_attester(ffi_bindings::BytesView(fake_evidence));
  if (attester.error != nullptr) {
    LOG(FATAL) << "Failed to create attester";
  }
  ffi_bindings::free_rust_bytes_contents(fake_evidence);

  auto fake_endorsements =
      bindings::new_fake_endorsements(ffi_bindings::BytesView(kFakePlatform));
  auto endorser =
      bindings::new_simple_endorser(ffi_bindings::BytesView(fake_endorsements));
  if (endorser.error != nullptr) {
    LOG(FATAL) << "Failed to create attester";
  }

  ffi_bindings::free_rust_bytes_contents(fake_endorsements);

  auto builder = SessionConfigBuilder(AttestationType::kSelfUnidirectional,
                                      HandshakeType::kNoiseNN)
                     .AddSelfAttester(kFakeAttesterId, attester.result)
                     .AddSelfEndorser(kFakeAttesterId, endorser.result)
                     .AddSessionBinder(kFakeAttesterId, signing_key);

  bindings::free_signing_key(signing_key);

  return builder.Build();
}

TEST(PiClientTest, RequestResponseDecryptionSucceeds) {
  auto client_session_or = ClientSession::Create(TestConfigAttestedNNClient());
  ASSERT_TRUE(client_session_or.ok());
  auto client_session = std::move(client_session_or.value());

  auto server_session_or =
      oak::session::ServerSession::Create(TestConfigAttestedNNServer());
  ASSERT_TRUE(server_session_or.ok());
  auto server_session = std::move(server_session_or.value());

  // Perform handshake
  while (!client_session->IsOpen() || !server_session->IsOpen()) {
    auto client_msg = client_session->GetOutgoingMessage();
    if (client_msg.ok() && client_msg->has_value()) {
      server_session->PutIncomingMessage(client_msg->value());
    }
    auto server_msg = server_session->GetOutgoingMessage();
    if (server_msg.ok() && server_msg->has_value()) {
      client_session->PutIncomingMessage(server_msg->value());
    }
  }

  ASSERT_TRUE(client_session->IsOpen());
  ASSERT_TRUE(server_session->IsOpen());

  // Client sends request
  std::string plaintext_request = "test prompt";
  auto write_status = client_session->Write(plaintext_request);
  ASSERT_TRUE(write_status.ok());

  auto encrypted_request = client_session->GetOutgoingMessage();
  ASSERT_TRUE(encrypted_request.ok());
  ASSERT_TRUE(encrypted_request->has_value());

  // Server receives and decrypts
  server_session->PutIncomingMessage(encrypted_request->value());
  auto decrypted_request_or = server_session->ReadToRustBytes();
  ASSERT_TRUE(decrypted_request_or.ok());
  ASSERT_TRUE(decrypted_request_or->has_value());
  std::string decrypted_bytes =
      static_cast<std::string>(decrypted_request_or->value());
  EXPECT_EQ(decrypted_bytes, plaintext_request);

  // Server sends response
  ::mdi::privatearatea::PcsPrivateArateaResponse proto_response;
  proto_response.set_request_id(42);
  auto* candidate =
      proto_response.mutable_generate_content_response()->add_candidates();
  candidate->mutable_content()->add_parts()->set_text("generated answer");
  candidate->set_finish_reason(::mdi::privatearatea::PcsCandidate::STOP);
  std::string serialized_response = proto_response.SerializeAsString();

  auto server_write_status = server_session->Write(serialized_response);
  ASSERT_TRUE(server_write_status.ok());

  auto encrypted_response = server_session->GetOutgoingMessage();
  ASSERT_TRUE(encrypted_response.ok());
  ASSERT_TRUE(encrypted_response->has_value());

  // Client receives and decrypts
  client_session->PutIncomingMessage(encrypted_response->value());
  auto decrypted_response_or = client_session->ReadToRustBytes();
  ASSERT_TRUE(decrypted_response_or.ok());
  ASSERT_TRUE(decrypted_response_or->has_value());

  std::string payload =
      static_cast<std::string>(decrypted_response_or->value());

  ::mdi::privatearatea::PcsPrivateArateaResponse parsed_response;
  ASSERT_TRUE(parsed_response.ParseFromString(payload));
  EXPECT_EQ(parsed_response.request_id(), 42);
  EXPECT_EQ(parsed_response.generate_content_response()
                .candidates(0)
                .content()
                .parts(0)
                .text(),
            "generated answer");
  EXPECT_EQ(
      parsed_response.generate_content_response().candidates(0).finish_reason(),
      ::mdi::privatearatea::PcsCandidate::STOP);
}

TEST(PiClientTest, RequestResponseDecryptionWithEmptyResponseSucceeds) {
  auto client_session_or = ClientSession::Create(TestConfigAttestedNNClient());
  ASSERT_TRUE(client_session_or.ok());
  auto client_session = std::move(client_session_or.value());

  auto server_session_or =
      oak::session::ServerSession::Create(TestConfigAttestedNNServer());
  ASSERT_TRUE(server_session_or.ok());
  auto server_session = std::move(server_session_or.value());

  // Perform handshake
  while (!client_session->IsOpen() || !server_session->IsOpen()) {
    auto client_msg = client_session->GetOutgoingMessage();
    if (client_msg.ok() && client_msg->has_value()) {
      server_session->PutIncomingMessage(client_msg->value());
    }
    auto server_msg = server_session->GetOutgoingMessage();
    if (server_msg.ok() && server_msg->has_value()) {
      client_session->PutIncomingMessage(server_msg->value());
    }
  }

  ASSERT_TRUE(client_session->IsOpen());
  ASSERT_TRUE(server_session->IsOpen());
  // Server sends response without any text parts (e.g., due to safety filter)
  ::mdi::privatearatea::PcsPrivateArateaResponse proto_response;
  proto_response.set_request_id(43);
  auto* candidate =
      proto_response.mutable_generate_content_response()->add_candidates();
  std::string serialized_response = proto_response.SerializeAsString();

  auto server_write_status = server_session->Write(serialized_response);
  ASSERT_TRUE(server_write_status.ok());

  auto encrypted_response = server_session->GetOutgoingMessage();
  ASSERT_TRUE(encrypted_response.ok());
  ASSERT_TRUE(encrypted_response->has_value());

  // Client receives and decrypts
  client_session->PutIncomingMessage(encrypted_response->value());
  auto decrypted_response_or = client_session->ReadToRustBytes();
  ASSERT_TRUE(decrypted_response_or.ok());
  ASSERT_TRUE(decrypted_response_or->has_value());

  std::string payload =
      static_cast<std::string>(decrypted_response_or->value());

  ::mdi::privatearatea::PcsPrivateArateaResponse parsed_response;
  ASSERT_TRUE(parsed_response.ParseFromString(payload));
  EXPECT_EQ(parsed_response.request_id(), 43);
  EXPECT_EQ(parsed_response.generate_content_response().candidates_size(), 1);
  EXPECT_EQ(parsed_response.generate_content_response()
                .candidates(0)
                .content()
                .parts_size(),
            0);
}

TEST(PiClientTest, InitializeFailsWhenServerIsUnreachable) {
  auto client_or = CreatePiClient("localhost:12345", 100);

  // Initialize now performs the handshake, so it should fail if
  // unreachable.
  ASSERT_TRUE(client_or.ok());
  auto client = std::move(client_or.value());
  auto init_status = client->Initialize();
  EXPECT_FALSE(init_status.ok());
  EXPECT_THAT(init_status.message(),
              testing::AnyOf(
                  testing::HasSubstr("ExchangeHandshakeMessages failed"),
                  testing::HasSubstr("Failed to open verification keys file"),
                  testing::HasSubstr("ClientSession::Create failed")));
}

TEST(PiClientTest, InitializeDoesNotFailOnInvalidFeatureId) {
  auto client_or = CreatePiClient("localhost:12345", 999);
  ASSERT_TRUE(client_or.ok());
  auto client = std::move(client_or.value());
  auto init_status = client->Initialize();
  EXPECT_FALSE(init_status.ok());
  EXPECT_NE(init_status.code(), absl::StatusCode::kInvalidArgument);
}

TEST(PiClientTest, CreatePiClientAcceptsRuntimeConfig) {
  ::fcp::confidentialcompute::RuntimeConfig runtime_config;
  runtime_config.set_max_generated_tokens(64);
  runtime_config.set_temperature_diff(-0.5);
  runtime_config.set_thinking_budget(512);
  auto client_or = CreatePiClient("localhost:12345", 100, runtime_config);
  ASSERT_TRUE(client_or.ok());
  EXPECT_NE(client_or.value(), nullptr);
}

TEST(PiClientTest, BuildPrivateArateaRequestOmitsUnsetThinkingBudget) {
  ::fcp::confidentialcompute::RuntimeConfig runtime_config;
  auto request =
      internal::BuildPrivateArateaRequest(100, {"hello"}, runtime_config);
  EXPECT_FALSE(request.generate_content_request().has_generation_config());
}

TEST(PiClientTest, BuildPrivateArateaRequestForwardsZeroThinkingBudget) {
  ::fcp::confidentialcompute::RuntimeConfig runtime_config;
  runtime_config.set_thinking_budget(0);
  auto request =
      internal::BuildPrivateArateaRequest(100, {"hello"}, runtime_config);
  ASSERT_TRUE(request.generate_content_request().has_generation_config());
  const auto& generation_config =
      request.generate_content_request().generation_config();
  ASSERT_TRUE(generation_config.has_thinking_config());
  EXPECT_TRUE(generation_config.thinking_config().has_thinking_budget());
  EXPECT_EQ(generation_config.thinking_config().thinking_budget(), 0);
}

TEST(PiClientTest,
     BuildPrivateArateaRequestForwardsNegativeOneAndPositiveBudget) {
  ::fcp::confidentialcompute::RuntimeConfig dynamic_config;
  dynamic_config.set_thinking_budget(-1);
  auto dynamic_request =
      internal::BuildPrivateArateaRequest(100, {"hello"}, dynamic_config);
  EXPECT_EQ(dynamic_request.generate_content_request()
                .generation_config()
                .thinking_config()
                .thinking_budget(),
            -1);

  ::fcp::confidentialcompute::RuntimeConfig budget_config;
  budget_config.set_max_generated_tokens(128);
  budget_config.set_temperature_diff(-0.3);
  budget_config.set_thinking_budget(512);
  auto budget_request =
      internal::BuildPrivateArateaRequest(100, {"hello"}, budget_config);
  const auto& generation_config =
      budget_request.generate_content_request().generation_config();
  EXPECT_EQ(generation_config.max_output_tokens(), 128);
  EXPECT_FLOAT_EQ(generation_config.temperature(), 0.7f);
  EXPECT_EQ(generation_config.thinking_config().thinking_budget(), 512);
}

// The PcsGenerationConfig and PcsThinkingConfig subsets must stay
// wire-compatible with the server's GenerationConfig (temperature = 1,
// max_output_tokens = 5, thinking_config = 10) and ThinkingConfig
// (thinking_budget = 1).
TEST(PiClientTest, PcsGenerationConfigFieldNumbersMatchServerProto) {
  const auto* descriptor =
      ::mdi::privatearatea::PcsGenerationConfig::descriptor();
  ASSERT_NE(descriptor->FindFieldByName("temperature"), nullptr);
  EXPECT_EQ(descriptor->FindFieldByName("temperature")->number(), 1);
  ASSERT_NE(descriptor->FindFieldByName("max_output_tokens"), nullptr);
  EXPECT_EQ(descriptor->FindFieldByName("max_output_tokens")->number(), 5);
  ASSERT_NE(descriptor->FindFieldByName("thinking_config"), nullptr);
  EXPECT_EQ(descriptor->FindFieldByName("thinking_config")->number(), 10);

  const auto* thinking_descriptor =
      ::mdi::privatearatea::PcsThinkingConfig::descriptor();
  ASSERT_NE(thinking_descriptor->FindFieldByName("thinking_budget"), nullptr);
  EXPECT_EQ(thinking_descriptor->FindFieldByName("thinking_budget")->number(),
            1);

  const auto* request_descriptor =
      ::mdi::privatearatea::PcsGenerateContentRequest::descriptor();
  ASSERT_NE(request_descriptor->FindFieldByName("generation_config"), nullptr);
  EXPECT_EQ(request_descriptor->FindFieldByName("generation_config")->number(),
            3);
}

TEST(PiClientTest, BuildPrivateArateaRequestSendsTextOnlyRequestAsOnePart) {
  auto request = internal::BuildPrivateArateaRequest(
      100, {"hello"}, ::fcp::confidentialcompute::RuntimeConfig());
  ASSERT_EQ(request.generate_content_request().contents_size(), 1);
  const auto& content = request.generate_content_request().contents(0);
  ASSERT_EQ(content.parts_size(), 1);
  EXPECT_EQ(content.parts(0).text(), "hello");
}

TEST(PiClientTest, BuildPrivateArateaRequestPutsMediaBeforePrompt) {
  // Media isn't UTF-8 text.
  const std::string audio("\x01\x00\xff", 3);
  inference::InferenceRequest inference_request;
  inference_request.prompt = "Transcribe.";
  inference_request.media_parts = {{"audio/ogg", audio}, {"image/png", "i"}};
  auto request = internal::BuildPrivateArateaRequest(
      100, inference_request, ::fcp::confidentialcompute::RuntimeConfig());

  ASSERT_EQ(request.generate_content_request().contents_size(), 1);
  const auto& content = request.generate_content_request().contents(0);
  ASSERT_EQ(content.parts_size(), 3);
  ASSERT_TRUE(content.parts(0).has_inline_data());
  EXPECT_EQ(content.parts(0).inline_data().mime_type(), "audio/ogg");
  EXPECT_EQ(content.parts(0).inline_data().data(), audio);
  ASSERT_TRUE(content.parts(1).has_inline_data());
  EXPECT_EQ(content.parts(1).inline_data().mime_type(), "image/png");
  EXPECT_EQ(content.parts(1).inline_data().data(), "i");
  ASSERT_TRUE(content.parts(2).has_text());
  EXPECT_EQ(content.parts(2).text(), "Transcribe.");
}

// PcsPart.inline_data and PcsBlob must stay wire-compatible with the server's
// Part (text = 1, inline_data = 2) and Blob (mime_type = 1, data = 2).
TEST(PiClientTest, PcsInlineDataFieldNumbersMatchServerProto) {
  const auto* part_descriptor = ::mdi::privatearatea::PcsPart::descriptor();
  ASSERT_NE(part_descriptor->FindFieldByName("text"), nullptr);
  EXPECT_EQ(part_descriptor->FindFieldByName("text")->number(), 1);
  ASSERT_NE(part_descriptor->FindFieldByName("inline_data"), nullptr);
  EXPECT_EQ(part_descriptor->FindFieldByName("inline_data")->number(), 2);

  const auto* blob_descriptor = ::mdi::privatearatea::PcsBlob::descriptor();
  ASSERT_NE(blob_descriptor->FindFieldByName("mime_type"), nullptr);
  EXPECT_EQ(blob_descriptor->FindFieldByName("mime_type")->number(), 1);
  ASSERT_NE(blob_descriptor->FindFieldByName("data"), nullptr);
  EXPECT_EQ(blob_descriptor->FindFieldByName("data")->number(), 2);
  EXPECT_EQ(blob_descriptor->FindFieldByName("data")->type(),
            google::protobuf::FieldDescriptor::TYPE_BYTES);
}

TEST(PiClientTest, ValidateMediaRequestRejectsEmptyAndOversized) {
  ::fcp::confidentialcompute::RuntimeConfig runtime_config;
  runtime_config.set_max_media_size_bytes(3);

  EXPECT_TRUE(internal::ValidateMediaRequest({"ok", {{"audio/ogg", "abc"}}},
                                             runtime_config)
                  .ok());
  EXPECT_EQ(internal::ValidateMediaRequest({"empty", {{"audio/ogg", ""}}},
                                           runtime_config)
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(internal::ValidateMediaRequest({"big", {{"audio/ogg", "abcd"}}},
                                           runtime_config)
                .code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(PiClientTest, ValidateMediaRequestUsesDefaultMaxSizeWhenUnset) {
  ::fcp::confidentialcompute::RuntimeConfig runtime_config;

  EXPECT_TRUE(internal::ValidateMediaRequest(
                  {"at limit", {{"audio/ogg", std::string(1 << 20, 'a')}}},
                  runtime_config)
                  .ok());
  EXPECT_EQ(
      internal::ValidateMediaRequest(
          {"over limit", {{"audio/ogg", std::string((1 << 20) + 1, 'a')}}},
          runtime_config)
          .code(),
      absl::StatusCode::kInvalidArgument);
}

TEST(PiClientTest, GenerateRejectsInvalidMediaBeforeSending) {
  ::fcp::confidentialcompute::RuntimeConfig runtime_config;
  runtime_config.set_max_media_size_bytes(3);
  auto client_or = CreatePiClient("localhost:12345", 100, runtime_config);
  ASSERT_TRUE(client_or.ok());

  EXPECT_EQ(
      (*client_or)->Generate({"empty", {{"audio/ogg", ""}}}).status().code(),
      absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(
      (*client_or)->Generate({"big", {{"audio/ogg", "abcd"}}}).status().code(),
      absl::StatusCode::kInvalidArgument);
}

TEST(PiClientTest, MapStreamErrorMapsInternalToInvalidArgumentForMedia) {
  absl::Status media_err = internal::MapStreamError(
      absl::StatusCode::kInternal, "malformed audio", /*has_media=*/true);
  EXPECT_EQ(media_err.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(media_err.message(), testing::HasSubstr("malformed audio"));

  absl::Status text_err = internal::MapStreamError(
      absl::StatusCode::kInternal, "server failure", /*has_media=*/false);
  EXPECT_EQ(text_err.code(), absl::StatusCode::kInternal);
  EXPECT_THAT(text_err.message(), testing::HasSubstr("server failure"));

  absl::Status other_err = internal::MapStreamError(
      absl::StatusCode::kUnavailable, "try again", /*has_media=*/true);
  EXPECT_EQ(other_err.code(), absl::StatusCode::kUnavailable);
}

}  // namespace
}  // namespace confidential_federated_compute::private_inference
