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
#ifndef CONFIDENTIAL_FEDERATED_COMPUTE_CONTAINERS_FED_SQL_KMS_SESSION_H_
#define CONFIDENTIAL_FEDERATED_COMPUTE_CONTAINERS_FED_SQL_KMS_SESSION_H_

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "containers/common/intervals/interval.h"
#include "containers/common/io/tabular/row_set.h"
#include "containers/common/local_inference/inference_model.h"
#include "containers/common/sqlite/sqlite_adapter.h"
#include "containers/fed_sql/inference_runner.h"
#include "containers/fed_sql/partition_private_state.h"
#include "containers/fed_sql/private_state.h"
#include "containers/fed_sql/range_tracker.h"
#include "containers/fed_sql/session_utils.h"
#include "containers/session.h"
#include "fcp/protos/confidentialcompute/blob_header.pb.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "fcp/protos/confidentialcompute/fed_sql_container_config.pb.h"
#include "fcp/protos/confidentialcompute/windowing_schedule.pb.h"
#include "google/protobuf/message.h"
#include "google/protobuf/repeated_ptr_field.h"
#include "tensorflow_federated/cc/core/impl/aggregation/core/intrinsic.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/checkpoint_aggregator.h"

namespace confidential_federated_compute::fed_sql {

// Configuration for KmsFedSqlSession.
struct KmsSessionConfiguration {
  // Optional inference model configuration for sessions.
  std::optional<local_inference::SessionInferenceConfiguration>
      inference_configuration;
  // Key IDs that have already expired and must be removed from the budget.
  absl::flat_hash_set<std::string> expired_key_ids;
  // The name of the query that executes on the device.
  std::string on_device_query_name;
  // The maximum number of output partitions allowed when using partitioned
  // aggregation.
  std::optional<uint64_t> max_output_partitions;
  // The minimum aggregation window duration in minutes.
  uint64_t min_agg_window_minutes = 0;
};

// FedSql implementation of Session interface that works in conjunction with the
// Confidential Federated Compute Key Management Service (CFC KMS). Not
// thread-safe.
class KmsFedSqlSession final : public confidential_federated_compute::Session {
 public:
  KmsFedSqlSession(
      std::unique_ptr<tensorflow_federated::aggregation::CheckpointAggregator>
          aggregator,
      const std::vector<tensorflow_federated::aggregation::Intrinsic>&
          intrinsics,
      std::shared_ptr<PrivateState> private_state,
      std::shared_ptr<MessageFactory> message_factory,
      confidential_federated_compute::Decryptor& decryptor,
      KmsSessionConfiguration config);

  // Configure the optional per-client SQL query.
  absl::StatusOr<fcp::confidentialcompute::ConfigureResponse> Configure(
      fcp::confidentialcompute::ConfigureRequest configure_request,
      Context& context) override;

  // Incorporates an input into a session. In the case of a client upload with
  // a range in the write configuration, the blob is aggregated promptly and
  // the range is recorded once a blob in it has been aggregated. In the case of
  // a client upload without a range, the blob is queued to be eventually
  // processed, but the processing may not finish until SessionCommit is
  // called. In the case of an intermediate partial aggregate, merging with the
  // session state is done promptly without requiring a SessionCommit call.
  //
  // Returns an error if the aggcore state may be invalid and the session
  // needs to be shut down.
  absl::StatusOr<fcp::confidentialcompute::WriteFinishedResponse> Write(
      fcp::confidentialcompute::WriteRequest write_request,
      std::string unencrypted_data, Context& context) override;

  // Run any session finalization logic and complete the session.
  // After finalization, the session state is no longer mutable.
  absl::StatusOr<fcp::confidentialcompute::FinalizeResponse> Finalize(
      fcp::confidentialcompute::FinalizeRequest request,
      fcp::confidentialcompute::BlobMetadata input_metadata,
      Context& context) override;

  // Accumulates queued blobs into the session state, or, if the blobs were
  // written with a range, ends the range so that the next Write can have a
  // different one.
  // Returns an error if the aggcore state may be invalid and the session needs
  // to be shut down.
  absl::StatusOr<fcp::confidentialcompute::CommitResponse> Commit(
      fcp::confidentialcompute::CommitRequest commit_request,
      Context& context) override;

 private:
  // How AGGREGATION_TYPE_ACCUMULATE Writes are processed. Set by the first
  // such Write in the session.
  enum class AccumulateMode {
    kUnset,
    // The Writes have no range. Inputs are buffered and aggregated on Commit,
    // which provides the range.
    kOnCommit,
    // The Writes have a range. Inputs are aggregated and the range is recorded
    // during the Write, and Commit ends the range.
    kOnWrite,
  };

  // Handles AGGREGATION_TYPE_ACCUMULATE type of Write.
  absl::StatusOr<fcp::confidentialcompute::WriteFinishedResponse> Accumulate(
      fcp::confidentialcompute::BlobMetadata metadata,
      std::string unencrypted_data,
      const fcp::confidentialcompute::FedSqlContainerWriteConfiguration&
          write_config);
  // Handles AGGREGATION_TYPE_ACCUMULATE_PRIVATE_STATE type of Write.
  absl::StatusOr<fcp::confidentialcompute::WriteFinishedResponse>
  AccumulatePrivateState(int64_t total_size_bytes, std::string release_token);
  // Handles AGGREGATION_TYPE_MERGE type of Write.
  absl::StatusOr<fcp::confidentialcompute::WriteFinishedResponse> Merge(
      fcp::confidentialcompute::BlobMetadata metadata,
      std::string unencrypted_data);
  absl::StatusOr<fcp::confidentialcompute::WriteFinishedResponse>
  MergePrivateState(int64_t total_size_bytes, std::string unencrypted_data);
  // Handles FINALIZATION_TYPE_SERIALIZE type of Finalize.
  absl::StatusOr<fcp::confidentialcompute::FinalizeResponse> Serialize(
      Context& context);
  // Handles FINALIZATION_TYPE_SERIALIZE_PRIVATE_STATE type of Finalize.
  absl::StatusOr<fcp::confidentialcompute::FinalizeResponse>
  SerializePrivateState(Context& context);
  // Handles FINALIZATION_TYPE_PARTITION type of Finalize.
  absl::StatusOr<fcp::confidentialcompute::FinalizeResponse> Partition(
      Context& context, uint64_t num_partitions);
  // Handles FINALIZATION_TYPE_REPORT_PARTITION type of Finalize.
  absl::StatusOr<fcp::confidentialcompute::FinalizeResponse> ReportPartition(
      Context& context);
  // Handles FINALIZATION_TYPE_REPORT_PRIVATE_STATE type of Finalize.
  absl::StatusOr<fcp::confidentialcompute::FinalizeResponse> ReportPrivateState(
      Context& context);
  // Handles FINALIZATION_TYPE_REPORT_AUTOTUNING_PARAMS type of Finalize.
  // This is used to return temporary encrypted autotuning parameters that are
  // used to run DP aggregation.
  absl::StatusOr<fcp::confidentialcompute::FinalizeResponse>
  ReportAutotuningParams(Context& context);

  // Produces the final aggregated report and returns the serialized checkpoint.
  absl::StatusOr<absl::Cord> BuildReport();

  // Commits rows, grouping by uncommitted Input. Returns any ignored
  // errors.
  absl::StatusOr<std::vector<absl::Status>> CommitRowsGroupingByInput(
      std::vector<Input>&& uncommitted_inputs, const Interval<uint64_t>& range);

  // Runs the per-client SQL query on the input if configured, and aggregates
  // the result. Sets `input_status` to an error if the input was ignored.
  // Returns an error if the aggregator may be in an invalid state and the
  // session needs to be shut down.
  absl::Status AccumulateInput(Input input, absl::Status* input_status);

  // Validates that the aggregation window duration tracked in the range tracker
  // is at least min_agg_window_minutes_.
  absl::Status ValidateAggregationWindow(
      const RangeTracker& range_tracker) const;

  // Checks budget constraints from the KmsAssociatedData and updates the range
  // tracker.
  // This method supports the below cases:
  // 1. If associated_metadata contains a BlobHeader, checks the per-key
  //    budget and adds the key to the range tracker.
  // 2. If associated_metadata contains an AssociatedMetadata containing
  //    SessionTimeWindowMetadata, checks the time-window budget and merges
  //    the time window.
  absl::Status CheckBudgetAndUpdateRangeTracker(
      const fcp::confidentialcompute::BlobMetadata::HpkePlusAeadMetadata::
          KmsAssociatedData& kms_associated_data);

  // The aggregator used during the session to accumulate writes.
  std::unique_ptr<tensorflow_federated::aggregation::CheckpointAggregator>
      aggregator_;
  const std::vector<tensorflow_federated::aggregation::Intrinsic>& intrinsics_;
  std::optional<const SqlConfiguration> sql_configuration_;
  std::optional<InferenceRunner> inference_runner_;
  AccumulateMode accumulate_mode_ = AccumulateMode::kUnset;
  // Partially processed uncommitted inputs that will be accumulated the next
  // time SessionCommit is called. Only used in AccumulateMode::kOnCommit.
  std::vector<Input> uncommitted_inputs_;
  // Unique IDs for uncommitted inputs. In legacy mode, stores blob IDs; in
  // time-window budget mode, stores privacy IDs.
  absl::flat_hash_set<std::string> uncommitted_unique_ids_;
  // The range of the Writes since the last Commit. Only used in
  // AccumulateMode::kOnWrite.
  std::optional<Interval<uint64_t>> pending_range_;
  // Whether `pending_range_` has been added to `range_tracker_`, which happens
  // once an input in it has been aggregated. Only used in
  // AccumulateMode::kOnWrite.
  bool pending_range_recorded_ = false;
  // Tracks committed ranges of blobs for this session.
  RangeTracker range_tracker_;
  // Private state.
  std::shared_ptr<PrivateState> private_state_;
  // Prototype for the logged message. Used to create dynamic messages from
  // serialized message checkpoints.
  std::shared_ptr<MessageFactory> message_factory_;
  // The name of the query that executes on the device. This is used to prefix
  // message field-backed column names.
  std::string on_device_query_name_;
  // Tracks private state for output partitions.
  PartitionPrivateState partition_private_state_;
  // Decryptor used to unwrap release tokens when accumulating private state.
  confidential_federated_compute::Decryptor& decryptor_;
  // The maximum number of output partitions allowed when using partitioned
  // aggregation. If set to std::nullopt, then unpartitioned aggregation will
  // be used i.e. all aggregates are merged together in a single worker before
  // release.
  const std::optional<uint64_t> max_output_partitions_;
  // The minimum aggregation window duration in minutes. Budget updates are
  // rejected if the aggregation window is smaller than this constraint.
  const uint64_t min_agg_window_minutes_;
};

}  // namespace confidential_federated_compute::fed_sql

#endif  // CONFIDENTIAL_FEDERATED_COMPUTE_CONTAINERS_FED_SQL_KMS_SESSION_H_
