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

#include "attestation_token_verifier.h"

#include <memory>
#include <string>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "attestation_policy.pb.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "tink/config/global_registry.h"
#include "tink/jwt/jwk_set_converter.h"
#include "tink/jwt/jwt_key_templates.h"
#include "tink/jwt/jwt_signature_config.h"
#include "tink/keyset_handle.h"

namespace confidential_federated_compute::gcp {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

// Returns a JWKS holding the public key of a newly generated ES256 key.
absl::StatusOr<std::string> GenerateJwks() {
  absl::Status status = crypto::tink::JwtSignatureRegister();
  if (!status.ok()) return status;
  absl::StatusOr<std::unique_ptr<crypto::tink::KeysetHandle>> private_handle =
      crypto::tink::KeysetHandle::GenerateNew(
          crypto::tink::JwtEs256Template(),
          crypto::tink::KeyGenConfigGlobalRegistry());
  if (!private_handle.ok()) return private_handle.status();
  absl::StatusOr<std::unique_ptr<crypto::tink::KeysetHandle>> public_handle =
      (*private_handle)
          ->GetPublicKeysetHandle(crypto::tink::KeyGenConfigGlobalRegistry());
  if (!public_handle.ok()) return public_handle.status();
  return crypto::tink::JwkSetFromPublicKeysetHandle(**public_handle);
}

AttestationPolicy CreatePolicy() {
  AttestationPolicy policy;
  policy.set_verifier_type(AttestationPolicy::ITA);
  policy.set_max_sw_tcb_age_days(720);
  policy.set_max_hw_tcb_age_days(540);
  return policy;
}

TEST(CreateAttestationTokenVerifierTest, AcceptsPolicyWithImageDigest) {
  absl::StatusOr<std::string> jwks = GenerateJwks();
  ASSERT_THAT(jwks, IsOk());
  AttestationPolicy policy = CreatePolicy();
  policy.add_expected_image_digest("sha256:0123456789abcdef");

  EXPECT_THAT(CreateAttestationTokenVerifier(policy, *jwks, /*dump_jwt=*/false),
              IsOk());
}

TEST(CreateAttestationTokenVerifierTest, RejectsPolicyWithoutImageDigests) {
  absl::StatusOr<std::string> jwks = GenerateJwks();
  ASSERT_THAT(jwks, IsOk());

  EXPECT_THAT(
      CreateAttestationTokenVerifier(CreatePolicy(), *jwks, /*dump_jwt=*/false),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("expected_image_digest")));
}

}  // namespace
}  // namespace confidential_federated_compute::gcp
