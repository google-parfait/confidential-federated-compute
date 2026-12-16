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

#ifndef CONFIDENTIAL_FEDERATED_COMPUTE_LEARNING_CONTAINERS_PROGRAM_EXECUTOR_TEE_PRIVATE_STATE_H_
#define CONFIDENTIAL_FEDERATED_COMPUTE_LEARNING_CONTAINERS_PROGRAM_EXECUTOR_TEE_PRIVATE_STATE_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "absl/status/statusor.h"
#include "containers/common/time_budget/time_budget.h"
#include "program_executor_tee/budget.pb.h"

namespace confidential_federated_compute::program_executor_tee {

// Configuration of a program over sessionized data, from the policy and the
// initialization config.
struct SessionizedConfig {
  // The number of runs that may include any given minute. Must be positive.
  uint32_t access_budget;
  // The run's time window, from the earliest start to the latest end of its
  // privacy units' windows, in seconds since the epoch. Minute-aligned, with
  // the start inclusive and the end exclusive.
  uint64_t window_start_seconds;
  uint64_t window_end_seconds;
};

// PrivateState is a wrapper class for the manipulating the program executor
// private state that is persisted via KMS.
class PrivateState {
 public:
  ~PrivateState() = default;

  // Construct a PrivateState instance based on the initial state, if provided.
  // `sessionized` is set for programs over sessionized data, which use the
  // sessionized branch of the BudgetState; other programs use the upload
  // branch. A stored state from the other branch is rejected.
  static absl::StatusOr<std::unique_ptr<PrivateState>> CreatePrivateState(
      std::optional<std::string> initial_state,
      std::optional<SessionizedConfig> sessionized = std::nullopt);

  // Whether recovery from a given blob is permitted.
  bool AttemptRestoreRecovery(std::string recovery_blob_id,
                              const RecoveryInfo& recovery_info);

  // Whether saving recovery information is permitted.
  bool AllowSaveRecovery() const;

  // Whether any save recovery calls have been made in the current run or have
  // been committed to KMS in previous runs.
  bool HasPriorSaveRecovery() const;

  // Returns the RecoveryInfo to save for the given recovery value, recording
  // the committed recovery blob ID and, for programs over sessionized data,
  // the run's window and whether the run has spent its budget.
  RecoveryInfo CreateRecoveryInfo(std::string recovery_value) const;

  // Update the recovery blob ID to use for the next release operation.
  void SetRecoveryBlobId(std::string blob_id);

  // Return the "initial state" for use in a release operation.
  std::optional<std::string> GetState() const;

  // Commit a new "update state" and return it for use in a release operation.
  absl::StatusOr<std::string> CommitNewState();

 protected:
  PrivateState(std::optional<std::string> initial_state,
               BudgetState internal_state,
               std::optional<SessionizedConfig> sessionized,
               std::optional<TimeBudget> time_budget)
      : committed_serialized_state_(std::move(initial_state)),
        internal_state_(std::move(internal_state)),
        save_recovery_allowed_(!internal_state_.has_recovery_blob_id()),
        sessionized_(std::move(sessionized)),
        time_budget_(std::move(time_budget)) {}

 private:
  // Each release operation produces a release token containing a "initial
  // state" that must match KMS's current stored state as well as an "update
  // state" that KMS should update its stored state to.
  // The "initial state" to use for the next release operation.
  std::optional<std::string> committed_serialized_state_;

  // The internal state from which the "update state" can be derived for a
  // release operation. Opon a release operation, this becomes the committed
  // state.
  BudgetState internal_state_;

  // Whether the program is in a state that allows recovery information to be
  // saved. If the initial state when the program is executed indicates that
  // recovery information has been previously committed, then additional
  // recovery information may not be saved until the proper recovery information
  // is loaded.
  bool save_recovery_allowed_;

  // Set for programs over sessionized data.
  std::optional<SessionizedConfig> sessionized_;
  // The time-based budget, for programs over sessionized data.
  std::optional<TimeBudget> time_budget_;
  // Whether this run has spent the budget for its window, for programs over
  // sessionized data. Each run spends it on its first release.
  bool budget_spent_ = false;
  // The recovery blob id of this run, for programs over sessionized data. Each
  // release commits it to the state, replacing the previous run's.
  std::optional<std::string> run_recovery_blob_id_;
};

}  // namespace confidential_federated_compute::program_executor_tee

#endif  // CONFIDENTIAL_FEDERATED_COMPUTE_LEARNING_CONTAINERS_PROGRAM_EXECUTOR_TEE_PRIVATE_STATE_H_