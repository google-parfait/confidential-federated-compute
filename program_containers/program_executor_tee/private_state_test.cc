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

#include <memory>
#include <optional>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "program_executor_tee/budget.pb.h"

namespace confidential_federated_compute::program_executor_tee {
namespace {

TEST(PrivateStateTest, CreatePrivateState_NoInitialState) {
  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(std::nullopt);
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  // Saving recovery information should automatically be allowed when there is
  // no initial state.
  EXPECT_TRUE(state->AllowSaveRecovery());

  // For the first release operation, the initial state should be empty and the
  // update state should show a counter incremented by 1.
  EXPECT_FALSE(state->GetState().has_value());
  BudgetState update_state;
  ASSERT_TRUE(update_state.ParseFromString(state->CommitNewState().value()));
  EXPECT_EQ(update_state.counter(), 1);
}

TEST(PrivateStateTest, CreatePrivateState_ExistingInitialState) {
  BudgetState initial_budget_state;
  initial_budget_state.set_counter(100);
  initial_budget_state.set_recovery_blob_id("some_blob_id");

  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(
          initial_budget_state.SerializeAsString());

  // Should succeed by parsing the initial state as a BudgetState.
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  // The committed state should match the serialized initial state.
  ASSERT_TRUE(state->GetState().has_value());
  BudgetState parsed_state;
  ASSERT_TRUE(parsed_state.ParseFromString(state->GetState().value()));
  EXPECT_EQ(parsed_state.counter(), 100);

  // CommitNewState should increment the counter.
  BudgetState update_state;
  ASSERT_TRUE(update_state.ParseFromString(state->CommitNewState().value()));
  EXPECT_EQ(update_state.counter(), 101);
}

TEST(PrivateStateTest, CreatePrivateState_ExhaustedBudgetNoRecovery) {
  BudgetState initial_budget_state;
  initial_budget_state.set_counter(100);

  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(
          initial_budget_state.SerializeAsString());

  ASSERT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(
      result.status().message(),
      "Programs may recover, but cannot run from scratch multiple times.");
}

TEST(PrivateStateTest, CreatePrivateState_InvalidInitialState) {
  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState("not a valid proto");

  // Should fail because the initial state cannot be parsed as a BudgetState.
  ASSERT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(result.status().message(),
            "Failed to parse initial state into BudgetState.");
}

TEST(PrivateStateTest, CreatePrivateState_MultipleCommits) {
  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(std::nullopt);
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  // First commit: counter should be 1.
  std::string first_commit = state->CommitNewState().value();
  BudgetState first_state;
  ASSERT_TRUE(first_state.ParseFromString(first_commit));
  EXPECT_EQ(first_state.counter(), 1);

  // GetState should now return the committed state.
  ASSERT_TRUE(state->GetState().has_value());
  EXPECT_EQ(state->GetState().value(), first_commit);

  // Second commit: counter should be 2.
  BudgetState second_state;
  ASSERT_TRUE(second_state.ParseFromString(state->CommitNewState().value()));
  EXPECT_EQ(second_state.counter(), 2);
}

TEST(PrivateStateTest, AllowRecovery_MatchingRecoveryBlobId) {
  BudgetState initial_budget_state;
  initial_budget_state.set_recovery_blob_id("blob_123");

  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(
          initial_budget_state.SerializeAsString());
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  RecoveryInfo recovery_info;
  recovery_info.set_committed_blob_id("other_blob");

  // Recovery should be allowed because recovery_blob_id matches
  // the recovery blob id in the internal BudgetState.
  EXPECT_TRUE(state->AttemptRestoreRecovery("blob_123", recovery_info));
}

TEST(PrivateStateTest, AllowRecovery_MatchingCommittedBlobId) {
  BudgetState initial_budget_state;
  initial_budget_state.set_recovery_blob_id("blob_123");

  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(
          initial_budget_state.SerializeAsString());
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  RecoveryInfo recovery_info;
  recovery_info.set_committed_blob_id("blob_123");

  // Recovery should be allowed because the committed blob id attached
  // to the recovery info matches the recovery blob id in the internal
  // BudgetState.
  EXPECT_TRUE(state->AttemptRestoreRecovery("other_blob", recovery_info));
}

TEST(PrivateStateTest, AllowRecovery_NoMatch) {
  BudgetState initial_budget_state;
  initial_budget_state.set_recovery_blob_id("blob_123");

  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(
          initial_budget_state.SerializeAsString());
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  RecoveryInfo recovery_info;
  recovery_info.set_committed_blob_id("other_blob");

  // Recovery should be denied because neither the recovery_blob_id nor the
  // committed_blob_id matches.
  EXPECT_FALSE(state->AttemptRestoreRecovery("different_blob", recovery_info));
}

TEST(PrivateStateTest, AllowRecovery_BothUnset) {
  // No recovery_blob_id in the initial state.
  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(std::nullopt);
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  // RecoveryInfo with no committed_blob_id set either.
  RecoveryInfo recovery_info;

  // Recovery should be allowed when both sides are in the initial state.
  EXPECT_TRUE(state->AttemptRestoreRecovery("any_blob_id", recovery_info));
}

TEST(PrivateStateTest, AllowRecovery_OnlyInternalUnset) {
  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(std::nullopt);
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  RecoveryInfo recovery_info;
  recovery_info.set_committed_blob_id("some_blob");

  // Recovery should be denied: internal state has no recovery_blob_id but the
  // RecoveryInfo has a committed_blob_id, so they are out of sync.
  EXPECT_FALSE(state->AttemptRestoreRecovery("any_blob_id", recovery_info));
}

TEST(PrivateStateTest, SetRecoveryBlobId) {
  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(std::nullopt);
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  state->SetRecoveryBlobId("new_blob_id");

  RecoveryInfo recovery_info;
  recovery_info.set_committed_blob_id("other_blob");

  // After setting the recovery blob ID, AllowRecovery should match on it.
  EXPECT_TRUE(state->AttemptRestoreRecovery("new_blob_id", recovery_info));
  EXPECT_FALSE(state->AttemptRestoreRecovery("wrong_blob_id", recovery_info));

  // CommitNewState should include the recovery blob ID.
  BudgetState committed;
  ASSERT_TRUE(committed.ParseFromString(state->CommitNewState().value()));
  EXPECT_EQ(committed.recovery_blob_id(), "new_blob_id");
}

TEST(PrivateStateTest, CreateRecoveryInfo_NoCommittedState) {
  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(std::nullopt);
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  // No committed state, so committed_blob_id should not be set.
  RecoveryInfo recovery_info = state->CreateRecoveryInfo("recovery_val");
  EXPECT_EQ(recovery_info.value(), "recovery_val");
  EXPECT_FALSE(recovery_info.has_committed_blob_id());
}

TEST(PrivateStateTest, CreateRecoveryInfo_FromInitialState) {
  BudgetState initial_budget_state;
  initial_budget_state.set_recovery_blob_id("initial_blob_id");

  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(
          initial_budget_state.SerializeAsString());
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  RecoveryInfo recovery_info = state->CreateRecoveryInfo("recovery_val");
  EXPECT_EQ(recovery_info.value(), "recovery_val");
  EXPECT_EQ(recovery_info.committed_blob_id(), "initial_blob_id");
}

TEST(PrivateStateTest, CreateRecoveryInfo_AfterCommit) {
  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(std::nullopt);
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  // No committed state yet.
  EXPECT_FALSE(
      state->CreateRecoveryInfo("recovery_val").has_committed_blob_id());

  // Set a recovery blob ID and commit.
  state->SetRecoveryBlobId("new_blob_id");
  ASSERT_TRUE(state->CommitNewState().ok());

  // After committing, committed_blob_id should be updated.
  EXPECT_EQ(state->CreateRecoveryInfo("recovery_val").committed_blob_id(),
            "new_blob_id");
}

TEST(PrivateStateTest, HasPriorSaveRecovery) {
  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(std::nullopt);
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  // Initially false for no recovery blob id.
  EXPECT_FALSE(state->HasPriorSaveRecovery());

  state->SetRecoveryBlobId("new_blob_id");
  // True after setting recovery blob id.
  EXPECT_TRUE(state->HasPriorSaveRecovery());

  BudgetState initial_budget_state;
  initial_budget_state.set_recovery_blob_id("initial_blob_id");
  absl::StatusOr<std::unique_ptr<PrivateState>> result2 =
      PrivateState::CreatePrivateState(
          initial_budget_state.SerializeAsString());
  ASSERT_TRUE(result2.ok());
  std::unique_ptr<PrivateState> state2 = std::move(result2.value());

  // True when initialized with state containing recovery blob id.
  EXPECT_TRUE(state2->HasPriorSaveRecovery());
}

TEST(PrivateStateTest, AllowSaveRecovery) {
  BudgetState initial_budget_state;
  initial_budget_state.set_recovery_blob_id("blob_123");

  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(
          initial_budget_state.SerializeAsString());
  ASSERT_TRUE(result.ok());
  std::unique_ptr<PrivateState> state = std::move(result.value());

  // Saving recovery information should be disallowed when the initial state
  // already has a recovery blob id (recovery must be restored first).
  EXPECT_FALSE(state->AllowSaveRecovery());

  // After a successful restore recovery operation, saving recovery information
  // should be permitted.
  RecoveryInfo recovery_info;
  ASSERT_TRUE(state->AttemptRestoreRecovery("blob_123", recovery_info));
  EXPECT_TRUE(state->AllowSaveRecovery());
}

// A one-day run window starting one day after the epoch.
constexpr uint64_t kWindowStart = 86400;
constexpr uint64_t kWindowEnd = 2 * 86400;

SessionizedConfig CreateSessionizedConfig(uint32_t access_budget = 1) {
  return SessionizedConfig{.access_budget = access_budget,
                           .window_start_seconds = kWindowStart,
                           .window_end_seconds = kWindowEnd};
}

TEST(PrivateStateTest, Sessionized_CreateWithoutInitialState) {
  // First run of a sessionized program starts with no prior KMS state.
  EXPECT_TRUE(
      PrivateState::CreatePrivateState(std::nullopt, CreateSessionizedConfig())
          .ok());
}

TEST(PrivateStateTest, Sessionized_CreateWithSessionizedState) {
  // A subsequent run of a sessionized program starts from previously committed
  // sessionized KMS state.
  BudgetState state;
  state.set_counter(3);
  state.mutable_sessionized()->set_recovery_blob_id("blob_id");
  EXPECT_TRUE(PrivateState::CreatePrivateState(state.SerializeAsString(),
                                               CreateSessionizedConfig())
                  .ok());
}

TEST(PrivateStateTest, Sessionized_RejectsStateOfUploadProgram) {
  // A sessionized program rejects KMS state committed by a non-sessionized
  // (upload) program, whether or not that state has a recovery blob id.
  BudgetState state_with_recovery;
  state_with_recovery.set_counter(3);
  state_with_recovery.set_recovery_blob_id("blob_id");
  absl::StatusOr<std::unique_ptr<PrivateState>> with_recovery_result =
      PrivateState::CreatePrivateState(state_with_recovery.SerializeAsString(),
                                       CreateSessionizedConfig());
  EXPECT_EQ(with_recovery_result.status().code(),
            absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(with_recovery_result.status().message(),
            "The stored state belongs to a non-sessionized program.");

  BudgetState state_without_recovery;
  state_without_recovery.set_counter(3);
  absl::StatusOr<std::unique_ptr<PrivateState>> without_recovery_result =
      PrivateState::CreatePrivateState(
          state_without_recovery.SerializeAsString(),
          CreateSessionizedConfig());
  EXPECT_EQ(without_recovery_result.status().code(),
            absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(without_recovery_result.status().message(),
            "The stored state belongs to a non-sessionized program.");
}

TEST(PrivateStateTest, Upload_RejectsStateOfSessionizedProgram) {
  // A non-sessionized (upload) program rejects KMS state committed by a
  // sessionized program.
  BudgetState state;
  state.set_counter(3);
  state.mutable_sessionized()->set_recovery_blob_id("blob_id");
  absl::StatusOr<std::unique_ptr<PrivateState>> result =
      PrivateState::CreatePrivateState(state.SerializeAsString());
  EXPECT_EQ(result.status().code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(result.status().message(),
            "The stored state belongs to a program over sessionized data.");
}

// Returns the BudgetState committed by `state`'s next release.
BudgetState Commit(PrivateState& state) {
  absl::StatusOr<std::string> committed = state.CommitNewState();
  EXPECT_TRUE(committed.ok()) << committed.status();
  BudgetState budget_state;
  EXPECT_TRUE(budget_state.ParseFromString(committed.value_or("")));
  return budget_state;
}

TEST(PrivateStateTest, Sessionized_FirstReleaseSpendsWindowBudget) {
  // The first release of a run spends 1 unit of budget across its entire
  // window; later releases in the same run do not spend budget again.
  std::unique_ptr<PrivateState> state =
      PrivateState::CreatePrivateState(std::nullopt, CreateSessionizedConfig())
          .value();

  BudgetState first = Commit(*state);
  EXPECT_EQ(first.counter(), 1);
  ASSERT_TRUE(first.has_sessionized());
  const auto& time_budget = first.sessionized().time_budget();
  EXPECT_EQ(time_budget.anchor_time(), kWindowStart);
  ASSERT_EQ(time_budget.intervals_size(), 1);
  EXPECT_EQ(time_budget.intervals(0).start_index(), 0);
  EXPECT_EQ(time_budget.intervals(0).count(), (kWindowEnd - kWindowStart) / 60);
  EXPECT_EQ(time_budget.intervals(0).remaining_budget(), 0);

  // Later releases of the same run don't spend the budget again.
  BudgetState second = Commit(*state);
  EXPECT_EQ(second.counter(), 2);
  EXPECT_EQ(second.sessionized().time_budget().SerializeAsString(),
            time_budget.SerializeAsString());
}

TEST(PrivateStateTest, Sessionized_NewRunOfSpentWindowFails) {
  // After a run exhausts the budget (access_budget=1) for a window, a new run
  // targeting the same window cannot release.
  std::unique_ptr<PrivateState> first_run =
      PrivateState::CreatePrivateState(std::nullopt, CreateSessionizedConfig())
          .value();
  std::string committed = first_run->CommitNewState().value();

  std::unique_ptr<PrivateState> second_run =
      PrivateState::CreatePrivateState(committed, CreateSessionizedConfig())
          .value();
  absl::StatusOr<std::string> result = second_run->CommitNewState();
  EXPECT_EQ(result.status().code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(result.status().message(),
            "The budget for the run's window is exhausted.");
}

TEST(PrivateStateTest, Sessionized_NewRunOfSpentWindowWithRemainingBudget) {
  // With access_budget=2, a second independent run targeting the same window
  // can release and consumes the remaining budget.
  std::unique_ptr<PrivateState> first_run =
      PrivateState::CreatePrivateState(std::nullopt, CreateSessionizedConfig(2))
          .value();
  std::string committed = first_run->CommitNewState().value();

  std::unique_ptr<PrivateState> second_run =
      PrivateState::CreatePrivateState(committed, CreateSessionizedConfig(2))
          .value();
  BudgetState state = Commit(*second_run);
  EXPECT_EQ(state.sessionized().time_budget().intervals(0).remaining_budget(),
            0);
}

TEST(PrivateStateTest, Sessionized_NewRunOfNextWindow) {
  // After a run exhausts the budget for [kWindowStart, kWindowEnd), a new run
  // for the adjacent next window succeeds and both consumed windows merge into
  // a single interval.
  std::unique_ptr<PrivateState> first_run =
      PrivateState::CreatePrivateState(std::nullopt, CreateSessionizedConfig())
          .value();
  std::string committed = first_run->CommitNewState().value();

  std::unique_ptr<PrivateState> second_run =
      PrivateState::CreatePrivateState(
          committed,
          SessionizedConfig{.access_budget = 1,
                            .window_start_seconds = kWindowEnd,
                            .window_end_seconds = kWindowEnd + 86400})
          .value();
  BudgetState state = Commit(*second_run);
  EXPECT_EQ(state.counter(), 2);
  const auto& time_budget = state.sessionized().time_budget();
  EXPECT_EQ(time_budget.anchor_time(), kWindowStart);
  ASSERT_EQ(time_budget.intervals_size(), 1);
  EXPECT_EQ(time_budget.intervals(0).start_index(), 0);
  EXPECT_EQ(time_budget.intervals(0).count(),
            2 * (kWindowEnd - kWindowStart) / 60);
  EXPECT_EQ(time_budget.intervals(0).remaining_budget(), 0);
}

TEST(PrivateStateTest, Sessionized_ReleaseReplacesRecoveryBlobId) {
  // A previous run committed "previous_run_blob_id". A new run saves its own
  // recovery blob without restoring the previous run's, chains to it, and
  // replaces it in KMS state on release.
  BudgetState previous_run_state;
  previous_run_state.set_counter(1);
  previous_run_state.mutable_sessionized()->set_recovery_blob_id(
      "previous_run_blob_id");
  std::unique_ptr<PrivateState> state =
      PrivateState::CreatePrivateState(previous_run_state.SerializeAsString(),
                                       CreateSessionizedConfig())
          .value();

  // A new run may save recovery information without restoring the previous
  // run's, and its recovery information chains to the previous run's.
  EXPECT_TRUE(state->AllowSaveRecovery());
  EXPECT_FALSE(state->HasPriorSaveRecovery());
  EXPECT_EQ(state->CreateRecoveryInfo("value").committed_blob_id(),
            "previous_run_blob_id");

  state->SetRecoveryBlobId("this_run_blob_id");
  EXPECT_TRUE(state->HasPriorSaveRecovery());
  EXPECT_EQ(Commit(*state).sessionized().recovery_blob_id(),
            "this_run_blob_id");
}

TEST(PrivateStateTest, Sessionized_ReleaseWithoutRecoveryClearsRecoveryBlobId) {
  // A previous run committed "previous_run_blob_id". A new run does not use
  // recovery and performs a standalone release, which spends its window's
  // budget and clears recovery_blob_id so the old run's recovery chain cannot
  // be restored later.
  BudgetState previous_run_state;
  previous_run_state.set_counter(1);
  previous_run_state.mutable_sessionized()->set_recovery_blob_id(
      "previous_run_blob_id");
  std::unique_ptr<PrivateState> state =
      PrivateState::CreatePrivateState(previous_run_state.SerializeAsString(),
                                       CreateSessionizedConfig())
          .value();

  EXPECT_FALSE(Commit(*state).sessionized().has_recovery_blob_id());
}

TEST(PrivateStateTest, Sessionized_RestoreFromStateRecoveryBlobId) {
  // KMS state has "blob_id" committed. Restoring a recovery blob with no
  // committed_blob_id fails when its id differs and succeeds when its id
  // matches "blob_id" (marking HasPriorSaveRecovery true).
  BudgetState previous_state;
  previous_state.set_counter(1);
  previous_state.mutable_sessionized()->set_recovery_blob_id("blob_id");
  std::unique_ptr<PrivateState> state =
      PrivateState::CreatePrivateState(previous_state.SerializeAsString(),
                                       CreateSessionizedConfig())
          .value();

  // Recovery information that doesn't chain to the committed recovery blob id.
  RecoveryInfo recovery_info = state->CreateRecoveryInfo("value");
  recovery_info.clear_committed_blob_id();
  EXPECT_FALSE(state->AttemptRestoreRecovery("other_blob_id", recovery_info));
  EXPECT_TRUE(state->AttemptRestoreRecovery("blob_id", recovery_info));
  EXPECT_TRUE(state->HasPriorSaveRecovery());
}

// Returns RecoveryInfo saved by a run with the default window.
RecoveryInfo MakeSessionizedRecoveryInfo(
    std::optional<std::string> committed_blob_id, bool budget_spent,
    uint64_t window_start = kWindowStart, uint64_t window_end = kWindowEnd) {
  RecoveryInfo recovery_info;
  recovery_info.set_value("value");
  if (committed_blob_id.has_value()) {
    recovery_info.set_committed_blob_id(*committed_blob_id);
  }
  recovery_info.set_window_start_seconds(window_start);
  recovery_info.set_window_end_seconds(window_end);
  recovery_info.set_budget_spent(budget_spent);
  return recovery_info;
}

// Returns the state committed by a run of the default window that saved
// recovery information with id `recovery_blob_id` and released.
std::string StateAfterRunThatReleased(const std::string& recovery_blob_id) {
  std::unique_ptr<PrivateState> run =
      PrivateState::CreatePrivateState(std::nullopt, CreateSessionizedConfig())
          .value();
  run->SetRecoveryBlobId(recovery_blob_id);
  return run->CommitNewState().value();
}

TEST(PrivateStateTest, Sessionized_CreateRecoveryInfoRecordsWindowAndBudget) {
  // CreateRecoveryInfo tags the recovery checkpoint with the run's window and
  // whether the run has spent its window's budget (false before release, true
  // after).
  std::unique_ptr<PrivateState> state =
      PrivateState::CreatePrivateState(std::nullopt, CreateSessionizedConfig())
          .value();
  RecoveryInfo before_release = state->CreateRecoveryInfo("value");
  EXPECT_EQ(before_release.value(), "value");
  EXPECT_EQ(before_release.window_start_seconds(), kWindowStart);
  EXPECT_EQ(before_release.window_end_seconds(), kWindowEnd);
  EXPECT_FALSE(before_release.budget_spent());

  ASSERT_TRUE(state->CommitNewState().ok());
  EXPECT_TRUE(state->CreateRecoveryInfo("value").budget_spent());
}

TEST(PrivateStateTest, Sessionized_RestoreRejectsRecoveryInfoOfAnotherWindow) {
  // A run rejects recovery info saved for a different window or without window
  // bounds, preventing cross-window recovery replay.
  std::unique_ptr<PrivateState> state =
      PrivateState::CreatePrivateState(StateAfterRunThatReleased("blob_id"),
                                       CreateSessionizedConfig())
          .value();
  EXPECT_FALSE(state->AttemptRestoreRecovery(
      "blob_id",
      MakeSessionizedRecoveryInfo(std::nullopt, /*budget_spent=*/true,
                                  kWindowEnd, kWindowEnd + 86400)));
  RecoveryInfo without_window;
  without_window.set_value("value");
  EXPECT_FALSE(state->AttemptRestoreRecovery("blob_id", without_window));
}

TEST(PrivateStateTest, Sessionized_ResumedRunDoesNotSpendBudgetAgain) {
  // A run saves checkpoint "blob_1" (with budget_spent=false, since checkpoints
  // are written before their paired release) and releases, spending the
  // window's access_budget=1 and committing recovery_blob_id="blob_1" to KMS.
  // Verify that resuming this run does not try to spend budget a second time
  // in either crash scenario:
  std::string state_after_release = StateAfterRunThatReleased("blob_1");

  // Case 1: The run crashed right after releasing and restores "blob_1".
  // Even though "blob_1" has budget_spent=false, matching KMS's committed
  // recovery_blob_id proves its paired release already spent the window's
  // budget, so budget_spent_ becomes true and another release succeeds.
  std::unique_ptr<PrivateState> resumed_1 =
      PrivateState::CreatePrivateState(state_after_release,
                                       CreateSessionizedConfig())
          .value();
  ASSERT_TRUE(resumed_1->AttemptRestoreRecovery(
      "blob_1",
      MakeSessionizedRecoveryInfo(std::nullopt, /*budget_spent=*/false)));
  EXPECT_TRUE(resumed_1->CreateRecoveryInfo("value").budget_spent());
  EXPECT_TRUE(resumed_1->CommitNewState().ok());

  // Case 2: After releasing with "blob_1", the run saved a later checkpoint
  // "blob_2" (chained to "blob_1" with budget_spent=true) and crashed before
  // releasing again. Restoring "blob_2" preserves budget_spent_=true so a
  // subsequent release succeeds even though remaining_budget is 0.
  std::unique_ptr<PrivateState> resumed_2 =
      PrivateState::CreatePrivateState(state_after_release,
                                       CreateSessionizedConfig())
          .value();
  ASSERT_TRUE(resumed_2->AttemptRestoreRecovery(
      "blob_2", MakeSessionizedRecoveryInfo("blob_1", /*budget_spent=*/true)));
  EXPECT_TRUE(resumed_2->CommitNewState().ok());
}

TEST(PrivateStateTest,
     Sessionized_RunRestoredBeforeItsFirstReleaseSpendsBudget) {
  // The previous run, for the next window, committed "previous_blob". This
  // run saved "blob_1", chaining to it, and restarted before releasing.
  BudgetState previous_run_state;
  previous_run_state.set_counter(1);
  previous_run_state.mutable_sessionized()->set_recovery_blob_id(
      "previous_blob");
  std::unique_ptr<PrivateState> state =
      PrivateState::CreatePrivateState(previous_run_state.SerializeAsString(),
                                       CreateSessionizedConfig())
          .value();
  ASSERT_TRUE(state->AttemptRestoreRecovery(
      "blob_1",
      MakeSessionizedRecoveryInfo("previous_blob", /*budget_spent=*/false)));
  BudgetState committed = Commit(*state);
  EXPECT_EQ(
      committed.sessionized().time_budget().intervals(0).remaining_budget(), 0);
}

TEST(PrivateStateTest, Sessionized_RerunOfSpentWindowCannotReuseBudget) {
  // A previous run of the same window released with "previous_blob"
  // committed. A rerun of the window saved "blob_1", chaining to it, and
  // restarted before releasing. With an access budget of 1, the rerun can't
  // release.
  std::unique_ptr<PrivateState> state =
      PrivateState::CreatePrivateState(
          StateAfterRunThatReleased("previous_blob"), CreateSessionizedConfig())
          .value();
  ASSERT_TRUE(state->AttemptRestoreRecovery(
      "blob_1",
      MakeSessionizedRecoveryInfo("previous_blob", /*budget_spent=*/false)));
  absl::StatusOr<std::string> result = state->CommitNewState();
  EXPECT_EQ(result.status().code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(result.status().message(),
            "The budget for the run's window is exhausted.");
}

}  // namespace
}  // namespace confidential_federated_compute::program_executor_tee