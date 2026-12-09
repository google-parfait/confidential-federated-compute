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

#ifndef CONFIDENTIAL_FEDERATED_COMPUTE_PROGRAM_CONTAINERS_PROGRAM_EXECUTOR_TEE_PRIVACY_UNITS_H_
#define CONFIDENTIAL_FEDERATED_COMPUTE_PROGRAM_CONTAINERS_PROGRAM_EXECUTOR_TEE_PRIVACY_UNITS_H_

#include <cstdint>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "containers/crypto.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "google/protobuf/repeated_ptr_field.h"

namespace confidential_federated_compute::program_executor_tee {

// The time window of a program run over sessionized data: the range from the
// earliest start to the latest end of its privacy units' windows, in seconds
// since the epoch, with the start inclusive and the end exclusive.
struct RunWindow {
  uint64_t start_seconds;
  uint64_t end_seconds;
};

// A privacy unit of a program over sessionized data: a privacy ID and a time
// window.
struct PrivacyUnit {
  std::string privacy_id;
  // The privacy unit's time window, in seconds since the epoch, with the start
  // inclusive and the end exclusive.
  uint64_t window_start_seconds;
  uint64_t window_end_seconds;
};

// The privacy units of a run, keyed by the serialized PrivacyUnitInput that the
// program uses as the key to fetch each privacy unit's blob.
using PrivacyUnits = absl::flat_hash_map<std::string, PrivacyUnit>;

// The validated privacy units of a run over sessionized data and their bounding
// time window.
struct ParsedPrivacyUnits {
  RunWindow run_window;
  PrivacyUnits privacy_units;
};

// Parses the serialized PrivacyUnitInputs given to a program over sessionized
// data in a single pass, decrypting their privacy IDs with `decryptor`, and
// checks that:
// - there is at least one privacy unit,
// - every privacy unit's time window is non-empty, minute-aligned, and at least
//   `min_privacy_unit_window_minutes` long, and
// - the time windows of privacy units with the same privacy ID don't overlap,
//   which also rules out duplicate privacy units.
//
// Returns the validated privacy units and the run's bounding time window
// (earliest start to latest end). The privacy IDs and time windows are claimed
// by untrusted code, so each one must also be confirmed against its blob's
// metadata via CheckPrivacyUnitBlob when the blob is fetched.
absl::StatusOr<ParsedPrivacyUnits> ParsePrivacyUnits(
    const google::protobuf::RepeatedPtrField<std::string>& entries,
    Decryptor& decryptor, uint64_t min_privacy_unit_window_minutes);

// Checks that a decrypted blob of a program over sessionized data belongs to
// the expected privacy unit.
//
// Successful decryption authenticates the blob's associated metadata, which
// carries its time window, and the protected metadata bundled with its data,
// which carries its privacy ID. Checking both against the privacy unit that
// was checked at initialization confirms the window claimed by untrusted code,
// and prevents the untrusted side from serving a different blob (e.g. another
// privacy unit of the same user) for a privacy unit.
absl::Status CheckPrivacyUnitBlob(
    const PrivacyUnit& privacy_unit,
    const fcp::confidentialcompute::AssociatedMetadata& associated_metadata,
    const fcp::confidentialcompute::ProtectedMetadata& protected_metadata);

}  // namespace confidential_federated_compute::program_executor_tee

#endif  // CONFIDENTIAL_FEDERATED_COMPUTE_PROGRAM_CONTAINERS_PROGRAM_EXECUTOR_TEE_PRIVACY_UNITS_H_
