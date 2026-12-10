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

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "containers/crypto.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "fcp/protos/confidentialcompute/construct_user_session.pb.h"
#include "fcp/protos/confidentialcompute/program_executor_tee_config.pb.h"
#include "google/protobuf/any.pb.h"
#include "google/protobuf/timestamp.pb.h"

namespace confidential_federated_compute::program_executor_tee {

namespace {

using ::fcp::confidentialcompute::AssociatedMetadata;
using ::fcp::confidentialcompute::EncryptedAssociatedMetadata;
using ::fcp::confidentialcompute::PrivacyIdMetadata;
using ::fcp::confidentialcompute::PrivacyUnitInput;
using ::fcp::confidentialcompute::ProtectedMetadata;
using ::fcp::confidentialcompute::SessionTimeWindowMetadata;

// Converts a minute-aligned, non-negative timestamp to seconds since the epoch.
absl::StatusOr<uint64_t> ToSeconds(const google::protobuf::Timestamp& time) {
  if (time.seconds() < 0 || time.nanos() != 0 || time.seconds() % 60 != 0) {
    return absl::InvalidArgumentError(
        "Privacy unit windows must be minute-aligned and non-negative.");
  }
  return static_cast<uint64_t>(time.seconds());
}

}  // namespace

absl::StatusOr<ParsedPrivacyUnits> ParsePrivacyUnits(
    const google::protobuf::RepeatedPtrField<std::string>& entries,
    Decryptor& decryptor, uint64_t min_privacy_unit_window_minutes) {
  if (entries.empty()) {
    return absl::InvalidArgumentError(
        "Programs over sessionized data require at least one privacy unit.");
  }

  RunWindow run_window{.start_seconds = UINT64_MAX, .end_seconds = 0};
  PrivacyUnits privacy_units;
  // The time windows of the privacy units of each privacy ID.
  absl::flat_hash_map<std::string, std::vector<std::pair<uint64_t, uint64_t>>>
      windows_by_privacy_id;
  for (const std::string& entry : entries) {
    PrivacyUnitInput input;
    if (!input.ParseFromString(entry)) {
      return absl::InvalidArgumentError("Failed to parse a PrivacyUnitInput.");
    }

    absl::StatusOr<uint64_t> start =
        ToSeconds(input.time_window_metadata().session_window_start());
    if (!start.ok()) return start.status();
    absl::StatusOr<uint64_t> end =
        ToSeconds(input.time_window_metadata().session_window_end());
    if (!end.ok()) return end.status();
    if (*start >= *end) {
      return absl::InvalidArgumentError(
          "A privacy unit's window must start before it ends.");
    }
    if (*end - *start < min_privacy_unit_window_minutes * 60) {
      return absl::InvalidArgumentError(
          "A privacy unit's window is shorter than "
          "min_privacy_unit_window_minutes.");
    }

    const EncryptedAssociatedMetadata::Entry& encrypted_privacy_id =
        input.privacy_id();
    google::protobuf::Any type_check;
    type_check.set_type_url(encrypted_privacy_id.type_url());
    if (!type_check.Is<PrivacyIdMetadata>()) {
      return absl::InvalidArgumentError(
          "The privacy ID of a privacy unit must be a PrivacyIdMetadata.");
    }
    // Only accept encrypted privacy IDs.
    if (!encrypted_privacy_id.metadata().has_hpke_plus_aead_data()) {
      return absl::InvalidArgumentError(
          "The privacy ID of a privacy unit must be encrypted.");
    }
    absl::StatusOr<std::string> serialized_privacy_id = decryptor.DecryptBlob(
        encrypted_privacy_id.metadata(), encrypted_privacy_id.ciphertext(),
        encrypted_privacy_id.metadata().hpke_plus_aead_data().key_id());
    if (!serialized_privacy_id.ok()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Failed to decrypt the privacy ID of a privacy unit: ",
                       serialized_privacy_id.status().message()));
    }
    PrivacyIdMetadata privacy_id_metadata;
    if (!privacy_id_metadata.ParseFromString(*serialized_privacy_id)) {
      return absl::InvalidArgumentError(
          "Failed to parse the privacy ID of a privacy unit.");
    }
    std::string privacy_id =
        std::move(*privacy_id_metadata.mutable_privacy_id());

    run_window.start_seconds = std::min(run_window.start_seconds, *start);
    run_window.end_seconds = std::max(run_window.end_seconds, *end);
    windows_by_privacy_id[privacy_id].emplace_back(*start, *end);
    privacy_units[entry] = PrivacyUnit{.privacy_id = std::move(privacy_id),
                                       .window_start_seconds = *start,
                                       .window_end_seconds = *end};
  }

  // A privacy ID's windows must be disjoint, so that no data is included in
  // more than one privacy unit. Equal windows (duplicate privacy units) also
  // overlap.
  for (auto& [privacy_id, windows] : windows_by_privacy_id) {
    std::sort(windows.begin(), windows.end());
    for (size_t i = 1; i < windows.size(); ++i) {
      if (windows[i].first < windows[i - 1].second) {
        return absl::InvalidArgumentError(
            "Privacy units with the same privacy ID have overlapping windows.");
      }
    }
  }
  return ParsedPrivacyUnits{.run_window = run_window,
                            .privacy_units = std::move(privacy_units)};
}

absl::Status CheckPrivacyUnitBlob(const PrivacyUnit& privacy_unit,
                                  const AssociatedMetadata& associated_metadata,
                                  const ProtectedMetadata& protected_metadata) {
  bool window_matches = false;
  for (const google::protobuf::Any& entry : associated_metadata.metadata()) {
    SessionTimeWindowMetadata time_window;
    if (entry.UnpackTo(&time_window)) {
      window_matches =
          time_window.session_window_start().nanos() == 0 &&
          time_window.session_window_end().nanos() == 0 &&
          time_window.session_window_start().seconds() ==
              static_cast<int64_t>(privacy_unit.window_start_seconds) &&
          time_window.session_window_end().seconds() ==
              static_cast<int64_t>(privacy_unit.window_end_seconds);
      break;
    }
  }
  if (!window_matches) {
    return absl::InvalidArgumentError(
        "The authenticated time window of the requested blob does not match "
        "its privacy unit.");
  }

  bool privacy_id_matches = false;
  for (const google::protobuf::Any& entry : protected_metadata.metadata()) {
    PrivacyIdMetadata privacy_id;
    if (entry.UnpackTo(&privacy_id)) {
      privacy_id_matches = privacy_id.privacy_id() == privacy_unit.privacy_id;
      break;
    }
  }
  if (!privacy_id_matches) {
    return absl::InvalidArgumentError(
        "The privacy ID of the requested blob does not match its privacy "
        "unit.");
  }
  return absl::OkStatus();
}

}  // namespace confidential_federated_compute::program_executor_tee
