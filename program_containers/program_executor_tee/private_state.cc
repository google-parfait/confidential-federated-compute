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

#include "program_executor_tee/private_state.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "containers/common/intervals/interval.h"
#include "containers/common/time_budget/time_budget.h"

namespace confidential_federated_compute::program_executor_tee {

absl::StatusOr<std::unique_ptr<PrivateState>> PrivateState::CreatePrivateState(
    std::optional<std::string> initial_state,
    std::optional<SessionizedConfig> sessionized) {
  BudgetState internal_state;
  if (initial_state.has_value() &&
      !internal_state.ParseFromString(initial_state.value())) {
    return absl::InvalidArgumentError(
        "Failed to parse initial state into BudgetState.");
  }

  // TODO: b/595357276 - Remove once all programs use sessionized inputs.
  if (!sessionized.has_value()) {
    if (internal_state.has_sessionized()) {
      return absl::FailedPreconditionError(
          "The stored state belongs to a program over sessionized data.");
    }
    // If there is an initial state but it does not contain recovery
    // information, it has already been run once before without support for
    // recovery.
    if (initial_state.has_value() && !internal_state.has_recovery_blob_id()) {
      return absl::FailedPreconditionError(
          "Programs may recover, but cannot run from scratch multiple times.");
    }
    return std::unique_ptr<PrivateState>(
        new PrivateState(std::move(initial_state), std::move(internal_state),
                         std::nullopt, std::nullopt));
  }

  if (initial_state.has_value() && !internal_state.has_sessionized()) {
    return absl::FailedPreconditionError(
        "The stored state belongs to a non-sessionized program.");
  }
  TimeBudget time_budget(sessionized->access_budget);
  ABSL_RETURN_IF_ERROR(
      time_budget.Parse(internal_state.sessionized().time_budget()));
  return std::unique_ptr<PrivateState>(
      new PrivateState(std::move(initial_state), std::move(internal_state),
                       std::move(sessionized), std::move(time_budget)));
}

bool PrivateState::AttemptRestoreRecovery(std::string recovery_blob_id,
                                          const RecoveryInfo& recovery_info) {
  // Recovery from a specific blob is allowed in the cases described below. Note
  // that the committed blob id in the blob's RecoveryInfo message represents
  // the recovery blob id in the BudgetState tracked by KMS at the time the
  // RecoveryInfo was generated. Permitted cases:
  // - The BudgetState tracked by KMS does not have a recovery blob id and the
  // RecoveryInfo does not have a committed blob id. This case represents
  // recovering from RecoveryInfo before any unencrypted value releases have
  // triggered commits to KMS.
  // - The recovery blob id in the BudgetState tracked by KMS matches this
  // recovery blob's id. This case represents recovering from the very last
  // RecoveryInfo message that was produced by the TEE.
  // - The recovery blob id in the BudgetState tracked by KMS matches the
  // committed blob id in the blob's RecoveryInfo message. This case represents
  // recovering from a RecoveryInfo message that is earlier than the last
  // RecoveryInfo message that was produced by the TEE but later than the
  // RecoveryInfo message released alongside the latest unencrypted results
  // (which would have been the last time an update to KMS was triggered).
  // Recovery is safe because we will not be able to go back in time to release
  // new versions of previously released unencrypted values.
  //
  // For programs over sessionized data, the same rules apply to the recovery
  // blob id of the most recent run that released results.
  std::optional<std::string> state_recovery_blob_id;
  if (sessionized_.has_value()) {
    // A recovery value may only be restored by a run with the same window, so
    // that progress computed from one window's data can't be released by a run
    // for another window without spending the first window's budget.
    if (recovery_info.window_start_seconds() !=
            sessionized_->window_start_seconds ||
        recovery_info.window_end_seconds() !=
            sessionized_->window_end_seconds) {
      return false;
    }
    if (internal_state_.sessionized().has_recovery_blob_id()) {
      state_recovery_blob_id = internal_state_.sessionized().recovery_blob_id();
    }
  } else if (internal_state_.has_recovery_blob_id()) {
    state_recovery_blob_id = internal_state_.recovery_blob_id();
  }
  if (!state_recovery_blob_id.has_value()) {
    // No recovery blob id is committed in KMS state (either this is the first
    // run, or the last release did not use recovery), so only a recovery blob
    // saved without a prior committed blob id may be restored.
    if (recovery_info.has_committed_blob_id()) {
      return false;
    }
  } else if (*state_recovery_blob_id != recovery_blob_id &&
             !(recovery_info.has_committed_blob_id() &&
               *state_recovery_blob_id == recovery_info.committed_blob_id())) {
    // A recovery blob id is committed in KMS state. Allow restoring either:
    //   1. That exact committed blob (e.g., if the run crashed after its paired
    //      release committed it), or
    //   2. A newer recovery blob whose `committed_blob_id` chains to it (e.g.,
    //      saved after that release or by a new run before its first release).
    return false;
  }
  if (sessionized_.has_value()) {
    // This run continues the run that saved the restored recovery information.
    // Because SaveRecoveryInfo writes a checkpoint before committing its paired
    // release, there are two ways the previous attempt may have already spent
    // this window's budget:
    //   1. `state_recovery_blob_id == recovery_blob_id`: the checkpoint was
    //      written before the release (so its `budget_spent` field is false),
    //      but its paired release committed this blob id to KMS.
    //   2. `recovery_info.budget_spent()`: a later checkpoint was saved after
    //      the run had already released and spent its window's budget.
    budget_spent_ = state_recovery_blob_id == recovery_blob_id ||
                    recovery_info.budget_spent();
    run_recovery_blob_id_ = std::move(recovery_blob_id);
  } else if (state_recovery_blob_id.has_value()) {
    // Since the recovery restoration succeeded, allow saving new recovery
    // information.
    save_recovery_allowed_ = true;
  }
  return true;
}

bool PrivateState::AllowSaveRecovery() const {
  // A run of a program over sessionized data may always save recovery
  // information: its recovery information chains to the state committed by
  // the previous run, and its first release replaces that run's recovery blob
  // id.
  return sessionized_.has_value() || save_recovery_allowed_;
}

bool PrivateState::HasPriorSaveRecovery() const {
  if (sessionized_.has_value()) {
    return run_recovery_blob_id_.has_value();
  }
  return internal_state_.has_recovery_blob_id();
}

RecoveryInfo PrivateState::CreateRecoveryInfo(
    std::string recovery_value) const {
  RecoveryInfo recovery_info;
  recovery_info.set_value(std::move(recovery_value));
  if (committed_serialized_state_.has_value()) {
    BudgetState committed_state;
    if (committed_state.ParseFromString(committed_serialized_state_.value())) {
      if (committed_state.has_sessionized()) {
        if (committed_state.sessionized().has_recovery_blob_id()) {
          recovery_info.set_committed_blob_id(
              committed_state.sessionized().recovery_blob_id());
        }
      } else if (committed_state.has_recovery_blob_id()) {
        recovery_info.set_committed_blob_id(committed_state.recovery_blob_id());
      }
    }
  }
  if (sessionized_.has_value()) {
    recovery_info.set_window_start_seconds(sessionized_->window_start_seconds);
    recovery_info.set_window_end_seconds(sessionized_->window_end_seconds);
    recovery_info.set_budget_spent(budget_spent_);
  }
  return recovery_info;
}

void PrivateState::SetRecoveryBlobId(std::string blob_id) {
  if (sessionized_.has_value()) {
    run_recovery_blob_id_ = std::move(blob_id);
  } else {
    internal_state_.set_recovery_blob_id(std::move(blob_id));
  }
}

std::optional<std::string> PrivateState::GetState() const {
  return committed_serialized_state_;
}

absl::StatusOr<std::string> PrivateState::CommitNewState() {
  if (sessionized_.has_value()) {
    // The first release of a run spends the budget of every minute of the
    // run's window. Later releases of the same run don't spend it again.
    if (!budget_spent_) {
      Interval<uint64_t> window(sessionized_->window_start_seconds,
                                sessionized_->window_end_seconds);
      if (!time_budget_->HasRemainingBudget(window)) {
        return absl::FailedPreconditionError(
            "The budget for the run's window is exhausted.");
      }
      ABSL_RETURN_IF_ERROR(time_budget_->UpdateBudget(window));
      budget_spent_ = true;
    }
    SessionizedState* state = internal_state_.mutable_sessionized();
    *state->mutable_time_budget() = time_budget_->Serialize();
    // Replace the previous run's recovery blob id with this run's, or clear
    // it if this run doesn't use recovery.
    if (run_recovery_blob_id_.has_value()) {
      state->set_recovery_blob_id(*run_recovery_blob_id_);
    } else {
      state->clear_recovery_blob_id();
    }
  }
  // The number of runs was already adjusted when this object was constructed,
  // and only the counter field should continue to change with each release.
  internal_state_.set_counter(internal_state_.counter() + 1);
  committed_serialized_state_ = internal_state_.SerializeAsString();
  return *committed_serialized_state_;
}

}  // namespace confidential_federated_compute::program_executor_tee