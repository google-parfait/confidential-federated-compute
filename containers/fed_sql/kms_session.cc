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
#include "containers/fed_sql/kms_session.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/escaping.h"
#include "containers/big_endian.h"
#include "containers/common/io/any_bundle.h"
#include "containers/common/io/tabular/input.h"
#include "containers/common/io/tabular/row_set.h"
#include "containers/common/privacy_id_utils.h"
#include "containers/common/sqlite/sqlite_adapter.h"
#include "containers/fed_sql/private_state.h"
#include "containers/fed_sql/session_utils.h"
#include "containers/session.h"
#include "fcp/confidentialcompute/constants.h"
#include "fcp/confidentialcompute/cose.h"
#include "fcp/confidentialcompute/time_window_utilities.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "fcp/protos/confidentialcompute/construct_user_session.pb.h"
#include "fcp/protos/confidentialcompute/fed_sql_container_config.pb.h"
#include "google/protobuf/message.h"
#include "google/protobuf/repeated_ptr_field.h"
#include "tensorflow_federated/cc/core/impl/aggregation/core/dp_fedsql_constants.h"
#include "tensorflow_federated/cc/core/impl/aggregation/core/intrinsic.h"
#include "tensorflow_federated/cc/core/impl/aggregation/core/mutable_vector_data.h"
#include "tensorflow_federated/cc/core/impl/aggregation/core/tensor_data.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/checkpoint_aggregator.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/config_converter.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/federated_compute_checkpoint_builder.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/federated_compute_checkpoint_parser.h"
#include "tensorflow_federated/cc/core/impl/aggregation/protocol/in_memory_checkpoint_parser.h"

namespace confidential_federated_compute::fed_sql {

namespace {
using ::fcp::confidential_compute::kEventTimeColumnName;
using ::fcp::confidential_compute::kPrivateLoggerEntryKey;
using ::fcp::confidentialcompute::AGGREGATION_TYPE_ACCUMULATE;
using ::fcp::confidentialcompute::AGGREGATION_TYPE_ACCUMULATE_PRIVATE_STATE;
using ::fcp::confidentialcompute::AGGREGATION_TYPE_MERGE;
using ::fcp::confidentialcompute::AGGREGATION_TYPE_MERGE_PRIVATE_STATE;
using ::fcp::confidentialcompute::AssociatedMetadata;
using ::fcp::confidentialcompute::BlobHeader;
using ::fcp::confidentialcompute::BlobMetadata;
using ::fcp::confidentialcompute::CommitRequest;
using ::fcp::confidentialcompute::CommitResponse;
using ::fcp::confidentialcompute::ConfigureRequest;
using ::fcp::confidentialcompute::ConfigureResponse;
using ::fcp::confidentialcompute::FedSqlContainerCommitConfiguration;
using ::fcp::confidentialcompute::FedSqlContainerFinalizeConfiguration;
using ::fcp::confidentialcompute::FedSqlContainerPartitionedOutputConfiguration;
using ::fcp::confidentialcompute::
    FedSqlContainerPartitionedOutputFinalizedState;
using ::fcp::confidentialcompute::FedSqlContainerWriteConfiguration;
using ::fcp::confidentialcompute::FINALIZATION_TYPE_PARTITION;
using ::fcp::confidentialcompute::FINALIZATION_TYPE_REPORT_AUTOTUNING_PARAMS;
using ::fcp::confidentialcompute::FINALIZATION_TYPE_REPORT_PARTITION;
using ::fcp::confidentialcompute::FINALIZATION_TYPE_REPORT_PRIVATE_STATE;
using ::fcp::confidentialcompute::FINALIZATION_TYPE_SERIALIZE;
using ::fcp::confidentialcompute::FINALIZATION_TYPE_SERIALIZE_PRIVATE_STATE;
using ::fcp::confidentialcompute::FinalizeRequest;
using ::fcp::confidentialcompute::FinalizeResponse;
using ::fcp::confidentialcompute::InferenceConfiguration;
using ::fcp::confidentialcompute::PrivacyIdMetadata;
using ::fcp::confidentialcompute::ProtectedMetadata;
using ::fcp::confidentialcompute::ReadResponse;
using ::fcp::confidentialcompute::SessionResponse;
using ::fcp::confidentialcompute::SessionTimeWindowMetadata;
using ::fcp::confidentialcompute::SqlQuery;
using ::fcp::confidentialcompute::WriteFinishedResponse;
using ::fcp::confidentialcompute::WriteRequest;
using ::google::protobuf::Message;
using ::tensorflow_federated::aggregation::CheckpointAggregator;
using ::tensorflow_federated::aggregation::CheckpointBuilder;
using ::tensorflow_federated::aggregation::CheckpointParser;
using ::tensorflow_federated::aggregation::
    FederatedComputeCheckpointBuilderFactory;
using ::tensorflow_federated::aggregation::
    FederatedComputeCheckpointParserFactory;
using ::tensorflow_federated::aggregation::InMemoryCheckpointParser;
using ::tensorflow_federated::aggregation::Intrinsic;
using ::tensorflow_federated::aggregation::Tensor;

// Attempts to unpack a BlobHeader from the kms_associated_data's
// associated_metadata field, either directly as a BlobHeader or from inside an
// AssociatedMetadata wrapper.
// Returns false if associated_metadata isn't set, or if it doesn't hold a
// BlobHeader either directly or within an AssociatedMetadata wrapper.
bool UnpackAssociatedBlobHeader(
    const BlobMetadata::HpkePlusAeadMetadata::KmsAssociatedData&
        kms_associated_data,
    BlobHeader* blob_header) {
  if (!kms_associated_data.has_associated_metadata()) {
    return false;
  }
  // Try to unpack the BlobHeader directly.
  if (kms_associated_data.associated_metadata().UnpackTo(blob_header)) {
    return true;
  }

  // Else try to unpack as AssociatedMetadata and look for a BlobHeader.
  AssociatedMetadata associated_metadata;
  if (kms_associated_data.associated_metadata().UnpackTo(
          &associated_metadata)) {
    for (const auto& entry : associated_metadata.metadata()) {
      if (entry.UnpackTo(blob_header)) {
        return true;
      }
    }
  }
  return false;
}

// Attempts to unpack an AssociatedMetadata from the kms_associated_data's
// associated_metadata field.
// Returns false if associated_metadata isn't set or doesn't hold an
// AssociatedMetadata message.
bool UnpackAssociatedMetadata(
    const BlobMetadata::HpkePlusAeadMetadata::KmsAssociatedData&
        kms_associated_data,
    AssociatedMetadata* associated_data) {
  if (!kms_associated_data.has_associated_metadata()) {
    return false;
  }
  return kms_associated_data.associated_metadata().UnpackTo(associated_data);
}

// Returns the value of `unique_id` that must fall in the input's range: the
// upper 64 bits of the hashed privacy ID in time-window budget mode, or of the
// blob ID otherwise.
uint64_t GetRangeKey(const std::string& unique_id, bool time_window_mode) {
  if (time_window_mode) {
    // We use the raw SHA256 hash (not masked to coarse privacy ID granularity)
    // because for non-overlapping ranges, each deterministic hash value falls
    // in exactly one range, preventing duplicate processing.
    return ComputeUpper64HashedPrivacyId(unique_id);
  }
  return LoadBigEndian<uint64_t>(unique_id);
}

}  // namespace

KmsFedSqlSession::KmsFedSqlSession(
    std::unique_ptr<tensorflow_federated::aggregation::CheckpointAggregator>
        aggregator,
    const std::vector<tensorflow_federated::aggregation::Intrinsic>& intrinsics,
    std::shared_ptr<PrivateState> private_state,
    std::shared_ptr<MessageFactory> message_factory,
    confidential_federated_compute::Decryptor& decryptor,
    KmsSessionConfiguration config)
    : aggregator_(std::move(aggregator)),
      intrinsics_(intrinsics),
      private_state_(std::move(private_state)),
      message_factory_(std::move(message_factory)),
      on_device_query_name_(std::move(config.on_device_query_name)),
      decryptor_(decryptor),
      max_output_partitions_(config.max_output_partitions),
      min_agg_window_minutes_(config.min_agg_window_minutes) {
  CHECK_OK(SqliteAdapter::Initialize());
  range_tracker_.SetExpiredKeys(config.expired_key_ids);
  if (config.inference_configuration.has_value()) {
    auto runner_or =
        InferenceRunner::BuildModel(config.inference_configuration.value());
    CHECK_OK(runner_or.status());
    inference_runner_ = std::move(*runner_or);
  }
};

absl::StatusOr<WriteFinishedResponse> KmsFedSqlSession::Write(
    WriteRequest request, std::string unencrypted_data, Context& context) {
  FedSqlContainerWriteConfiguration write_config;
  if (!request.first_request_configuration().UnpackTo(&write_config)) {
    return ToWriteFinishedResponse(absl::InvalidArgumentError(
        "Failed to parse FedSqlContainerWriteConfiguration."));
  }
  if (!aggregator_) {
    return absl::FailedPreconditionError("The aggregator is already released.");
  }

  switch (write_config.type()) {
    case AGGREGATION_TYPE_ACCUMULATE: {
      return Accumulate(std::move(*request.mutable_first_request_metadata()),
                        std::move(unencrypted_data), write_config);
    }
    case AGGREGATION_TYPE_MERGE: {
      return Merge(std::move(*request.mutable_first_request_metadata()),
                   std::move(unencrypted_data));
    }
    case AGGREGATION_TYPE_ACCUMULATE_PRIVATE_STATE: {
      return AccumulatePrivateState(
          request.first_request_metadata().total_size_bytes(),
          std::move(unencrypted_data));
    }
    case AGGREGATION_TYPE_MERGE_PRIVATE_STATE:
      return MergePrivateState(
          request.first_request_metadata().total_size_bytes(),
          std::move(unencrypted_data));
    default:
      return ToWriteFinishedResponse(absl::InvalidArgumentError(
          "AggCoreAggregationType must be specified."));
  }
}

template <typename T>
absl::Status PrependMessage(T message, const absl::Status& status) {
  return absl::Status(status.code(), absl::StrCat(message, status.message()));
}

absl::Status KmsFedSqlSession::CheckBudgetAndUpdateRangeTracker(
    const BlobMetadata::HpkePlusAeadMetadata::KmsAssociatedData&
        kms_associated_data) {
  // Try to unpack associated_metadata as AssociatedMetadata containing
  // SessionTimeWindowMetadata for time-window budget checking.
  AssociatedMetadata associated_metadata;
  if (UnpackAssociatedMetadata(kms_associated_data, &associated_metadata)) {
    for (const auto& metadata_entry : associated_metadata.metadata()) {
      SessionTimeWindowMetadata time_window_metadata;
      if (metadata_entry.UnpackTo(&time_window_metadata)) {
        Interval<uint64_t> time_window(
            time_window_metadata.session_window_start().seconds(),
            time_window_metadata.session_window_end().seconds());
        if (!private_state_->budget.HasRemainingBudget(time_window)) {
          return absl::FailedPreconditionError(
              absl::StrCat("No time-window budget remaining for interval: [",
                           time_window.start(), ", ", time_window.end(), ")"));
        }
        for (const auto& key_id : time_window_metadata.key_ids()) {
          if (key_id.empty()) {
            return absl::InvalidArgumentError(
                "Empty key id in SessionTimeWindowMetadata.");
          }
          if (!private_state_->budget.HasRemainingBudget(key_id)) {
            return absl::FailedPreconditionError(
                absl::StrCat("No budget remaining for key id: ",
                             absl::BytesToHexString(key_id)));
          }
        }
        range_tracker_.MergeAggWindow(time_window);
        return absl::OkStatus();
      }
    }
  }

  // Try to unpack a BlobHeader from associated_metadata for per-key budget
  // checking.
  BlobHeader header;
  if (UnpackAssociatedBlobHeader(kms_associated_data, &header)) {
    if (header.key_id().empty()) {
      return absl::InvalidArgumentError("Empty key id in BlobHeader.");
    }
    if (!private_state_->budget.HasRemainingBudget(header.key_id())) {
      return absl::FailedPreconditionError(
          absl::StrCat("No budget remaining for key id: ",
                       absl::BytesToHexString(header.key_id())));
    }
    range_tracker_.AddKey(header.key_id());
    return absl::OkStatus();
  }

  return absl::InvalidArgumentError(
      "Failed to parse kms_associated_data: could not unpack as "
      "AssociatedMetadata or BlobHeader");
}

absl::StatusOr<fcp::confidentialcompute::WriteFinishedResponse>
KmsFedSqlSession::Accumulate(
    fcp::confidentialcompute::BlobMetadata metadata,
    std::string unencrypted_data,
    const FedSqlContainerWriteConfiguration& write_config) {
  // TODO: Use
  // https://github.com/google-parfait/federated-compute/blob/main/fcp/base/scheduler.h
  // to asynchronously handle deserializing the checkpoint when it is
  // initially written to the session.
  // The metadata is expected to have encryption with KMS.
  if (!metadata.has_hpke_plus_aead_data() ||
      !metadata.hpke_plus_aead_data().has_kms_symmetric_key_associated_data()) {
    // Not having this indicates a problem with the configuration, which means
    // the session should be aborted.
    return absl::InternalError(
        "Unexpected blob metadata: must have encryption with KMS.");
  }

  // All Writes in a session must either have a range or not.
  AccumulateMode mode = write_config.has_range() ? AccumulateMode::kOnWrite
                                                 : AccumulateMode::kOnCommit;
  if (accumulate_mode_ == AccumulateMode::kUnset) {
    accumulate_mode_ = mode;
  } else if (accumulate_mode_ != mode) {
    return absl::FailedPreconditionError(
        "Either all or none of the AGGREGATION_TYPE_ACCUMULATE Writes in a "
        "session must have a range.");
  }
  if (mode == AccumulateMode::kOnWrite) {
    if (write_config.range().start() > write_config.range().end()) {
      return absl::InvalidArgumentError(
          "The range in the write configuration must have start <= end.");
    }
    Interval<uint64_t> range(write_config.range().start(),
                             write_config.range().end());
    if (!pending_range_.has_value()) {
      // Check the range before aggregating any inputs in it, since they can't
      // be removed from the aggregator later. The range itself is recorded
      // once an input in it has been aggregated, so that a range without
      // aggregated inputs isn't recorded.
      if (range_tracker_.GetRanges().Overlaps(range)) {
        return absl::FailedPreconditionError(
            absl::StrCat("Failed to write due to range [", range.start(), ", ",
                         range.end(), ") overlapping a committed range."));
      }
      pending_range_ = range;
    } else if (range != *pending_range_) {
      return absl::FailedPreconditionError(absl::StrCat(
          "All Writes between two Commits must have the same range. Range: [",
          range.start(), ", ", range.end(), "), expected range: [",
          pending_range_->start(), ", ", pending_range_->end(), ")"));
    }
  }

  const auto& kms_associated_data =
      metadata.hpke_plus_aead_data().kms_symmetric_key_associated_data();
  absl::Status budget_status =
      CheckBudgetAndUpdateRangeTracker(kms_associated_data);
  if (!budget_status.ok()) {
    return ToWriteFinishedResponse(budget_status);
  }

  // Inputs produced by Fn-based containers (e.g. construct_user_session) may
  // have ProtectedMetadata bundled with the checkpoint. If there is none, the
  // data is left unchanged and the protected metadata stays empty.
  ProtectedMetadata protected_metadata;
  UnbundleAny(protected_metadata, unencrypted_data);

  // Save the data size before moving it out so that it can be reported
  // back in metrics.
  size_t unencrypted_data_size = unencrypted_data.size();
  FederatedComputeCheckpointParserFactory parser_factory;
  absl::StatusOr<std::unique_ptr<CheckpointParser>> parser =
      parser_factory.Create(absl::Cord(std::move(unencrypted_data)));
  if (!parser.ok()) {
    return ToWriteFinishedResponse(PrependMessage(
        "Failed to deserialize checkpoint for AGGREGATION_TYPE_ACCUMULATE: ",
        parser.status()));
  }
  absl::StatusOr<Input> input;
  if (message_factory_ != nullptr) {
    input = CreateFromMessageCheckpoint(parser->get(), *message_factory_,
                                        on_device_query_name_);
  } else {
    auto inference_config =
        inference_runner_.has_value()
            ? std::optional<InferenceConfiguration>(
                  inference_runner_->GetInferenceConfiguration()
                      .initialize_configuration.inference_config())
            : std::nullopt;
    absl::StatusOr<std::vector<Tensor>> contents = Deserialize(
        sql_configuration_->input_schema, parser->get(), inference_config);
    if (!contents.ok()) {
      return ToWriteFinishedResponse(
          PrependMessage("Failed to deserialize checkpoint for "
                         "AGGREGATION_TYPE_ACCUMULATE: ",
                         contents.status()));
    }

    // TODO: Add a CreateFromTensorCheckpoint that's analogous to
    // CreateFromMessageCheckpoint, replacing the separate calls to Deserialize
    // and CreateFromTensors.
    input = Input::CreateFromTensors(std::move(contents.value()));
  }
  if (!input.ok()) {
    return ToWriteFinishedResponse(PrependMessage(
        "Failed to create input for AGGREGATION_TYPE_ACCUMULATE: ",
        input.status()));
  }

  // Uniqueness check: use privacy ID in time-window budget mode, blob ID
  // otherwise.
  const bool time_window_mode =
      range_tracker_.GetAggregationWindow().has_value();
  std::string unique_id;
  if (time_window_mode) {
    // The privacy ID is carried in the protected metadata.
    std::optional<std::string> privacy_id;
    for (const auto& entry : protected_metadata.metadata()) {
      PrivacyIdMetadata privacy_id_metadata;
      if (entry.UnpackTo(&privacy_id_metadata)) {
        privacy_id = privacy_id_metadata.privacy_id();
        break;
      }
    }
    if (!privacy_id.has_value()) {
      return ToWriteFinishedResponse(absl::InvalidArgumentError(
          "Missing PrivacyIdMetadata in time-window budget mode."));
    }
    unique_id = *std::move(privacy_id);
  } else {
    // Use the blob ID from the authenticated BlobHeader rather than
    // hpke_plus_aead_data.blob_id, which isn't covered by the associated data.
    BlobHeader header;
    if (!UnpackAssociatedBlobHeader(kms_associated_data, &header)) {
      return ToWriteFinishedResponse(absl::InvalidArgumentError(
          "Failed to unpack BlobHeader from kms_associated_data."));
    }
    unique_id = header.blob_id();
  }

  if (pending_range_.has_value()) {
    uint64_t range_key = GetRangeKey(unique_id, time_window_mode);
    if (!pending_range_->Contains(range_key)) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Failed to write due to ",
          time_window_mode ? "hashed privacy ID" : "blob ID (high 8 bytes)",
          " falling outside the range. Range: [", pending_range_->start(), ", ",
          pending_range_->end(), ")"));
    }
  }

  if (inference_runner_.has_value()) {
    ABSL_RETURN_IF_ERROR(inference_runner_->RunInference(*input));
  }

  auto [unused, inserted] = uncommitted_unique_ids_.insert(unique_id);
  if (!inserted) {
    return absl::FailedPreconditionError("Blob rejected due to duplicate ID");
  }

  if (accumulate_mode_ == AccumulateMode::kOnWrite) {
    absl::Status input_status;
    ABSL_RETURN_IF_ERROR(AccumulateInput(*std::move(input), &input_status));
    if (!input_status.ok()) {
      return ToWriteFinishedResponse(std::move(input_status));
    }
    if (!pending_range_recorded_) {
      if (!range_tracker_.AddRange(pending_range_->start(),
                                   pending_range_->end())) {
        return absl::FailedPreconditionError(
            "Failed to write due to conflicting ranges");
      }
      pending_range_recorded_ = true;
    }
  } else {
    uncommitted_inputs_.push_back(*std::move(input));
  }

  return ToWriteFinishedResponse(absl::OkStatus(), unencrypted_data_size);
}

absl::StatusOr<WriteFinishedResponse> KmsFedSqlSession::AccumulatePrivateState(
    int64_t total_size_bytes, std::string release_token) {
  absl::StatusOr<fcp::confidential_compute::UnwrappedReleaseToken>
      unwrapped_release_token = decryptor_.UnwrapReleaseToken(release_token);
  if (!unwrapped_release_token.ok()) {
    return ToWriteFinishedResponse(
        PrependMessage("Failed to unwrap release token in "
                       "AGGREGATION_TYPE_ACCUMULATE_PRIVATE_STATE: ",
                       unwrapped_release_token.status()));
  }

  if (unwrapped_release_token->dst_state == std::nullopt) {
    return ToWriteFinishedResponse(absl::InvalidArgumentError(
        "Corrupt release token in AGGREGATION_TYPE_ACCUMULATE_PRIVATE_STATE. "
        "dst_state should be non-empty, but found empty dst_state."));
  }

  absl::StatusOr<RangeTracker> range_tracker =
      RangeTracker::Parse(unwrapped_release_token->dst_state.value());
  if (!range_tracker.ok()) {
    return ToWriteFinishedResponse(
        PrependMessage("Failed to parse range tracker for dst_state in "
                       "AGGREGATION_TYPE_ACCUMULATE_PRIVATE_STATE: ",
                       range_tracker.status()));
  }

  if (!partition_private_state_.AddPartition(
          *range_tracker, unwrapped_release_token->serialized_symmetric_key)) {
    return ToWriteFinishedResponse(absl::FailedPreconditionError(
        "Failed to add partition's private state due to conflicts."));
  }

  return ToWriteFinishedResponse(absl::OkStatus(), total_size_bytes);
}

absl::StatusOr<fcp::confidentialcompute::WriteFinishedResponse>
KmsFedSqlSession::Merge(fcp::confidentialcompute::BlobMetadata metadata,
                        std::string unencrypted_data) {
  //  Merges can be immediately processed.
  ABSL_ASSIGN_OR_RETURN(RangeTracker other_range_tracker,
                        UnbundleRangeTracker(unencrypted_data));
  if (!range_tracker_.Merge(other_range_tracker)) {
    return absl::FailedPreconditionError(
        "Failed to merge due to conflicting ranges.");
  }

  absl::StatusOr<std::unique_ptr<CheckpointAggregator>> other =
      CheckpointAggregator::Deserialize(&intrinsics_,
                                        std::move(unencrypted_data));
  if (!other.ok()) {
    return ToWriteFinishedResponse(PrependMessage(
        "Failed to deserialize checkpoint for AGGREGATION_TYPE_MERGE: ",
        other.status()));
  }
  // In case of an error with MergeWith, the session is terminated, since we
  // can't guarantee that the aggregator is in a valid state. If this changes,
  // consider changing this logic to no longer return an error.
  absl::Status merge_status = aggregator_->MergeWith(std::move(*other.value()));
  if (!merge_status.ok()) {
    LOG(ERROR) << "CheckpointAggregator::MergeWith failed: " << merge_status;
    return merge_status;
  }
  return ToWriteFinishedResponse(absl::OkStatus(), metadata.total_size_bytes());
}

absl::StatusOr<fcp::confidentialcompute::WriteFinishedResponse>
KmsFedSqlSession::MergePrivateState(int64_t total_size_bytes,
                                    std::string unencrypted_data) {
  absl::StatusOr<PartitionPrivateState> partition_private_state =
      PartitionPrivateState::Parse(unencrypted_data);
  if (!partition_private_state.ok()) {
    return ToWriteFinishedResponse(
        PrependMessage("Failed to parse PartitionPrivateState in "
                       "AGGREGATION_TYPE_MERGE_PRIVATE_STATE: ",
                       partition_private_state.status()));
  }
  if (!partition_private_state_.Merge(partition_private_state.value())) {
    return ToWriteFinishedResponse(absl::InvalidArgumentError(
        "Failed to merge PartitionPrivateState due to conflicts."));
  }
  return ToWriteFinishedResponse(absl::OkStatus(), total_size_bytes);
}

absl::StatusOr<std::vector<absl::Status>>
KmsFedSqlSession::CommitRowsGroupingByInput(
    std::vector<Input>&& uncommitted_inputs, const Interval<uint64_t>& range) {
  std::vector<absl::Status> ignored_errors;

  const bool time_window_mode =
      range_tracker_.GetAggregationWindow().has_value();
  for (const auto& unique_id : uncommitted_unique_ids_) {
    uint64_t range_key = GetRangeKey(unique_id, time_window_mode);
    if (range.Contains(range_key)) {
      continue;
    }
    if (time_window_mode) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Failed to commit due to hashed privacy ID falling outside the "
          "range. Range: [",
          range.start(), ", ", range.end(), ")"));
    }
    return absl::FailedPreconditionError(
        absl::StrCat("Failed to commit due to blob ID conflicting with the "
                     "range. Range: [",
                     range.start(), ", ", range.end(),
                     "), blob id (high 8 bytes): ", range_key));
  }

  for (auto& uncommitted_input : uncommitted_inputs) {
    absl::Status input_status;
    ABSL_RETURN_IF_ERROR(
        AccumulateInput(std::move(uncommitted_input), &input_status));
    if (!input_status.ok()) {
      // Ignore this blob, but continue processing other blobs.
      ignored_errors.push_back(std::move(input_status));
    }
  }
  return ignored_errors;
}

absl::Status KmsFedSqlSession::AccumulateInput(Input input,
                                               absl::Status* input_status) {
  std::unique_ptr<CheckpointParser> parser;
  // Execute the per-client SQL query if configured.
  if (sql_configuration_.has_value()) {
    ABSL_ASSIGN_OR_RETURN(RowSet row_set, RowSet::Create(&input));
    absl::StatusOr<std::vector<Tensor>> sql_result =
        SqliteAdapter::ExecuteQuery(*sql_configuration_, row_set);
    if (!sql_result.ok()) {
      *input_status = sql_result.status();
      return absl::OkStatus();
    }
    parser = std::make_unique<InMemoryCheckpointParser>(*std::move(sql_result));
  } else {
    absl::StatusOr<std::vector<Tensor>> tensors =
        std::move(input).MoveToTensors();
    if (!tensors.ok()) {
      *input_status = tensors.status();
      return absl::OkStatus();
    }
    parser = std::make_unique<InMemoryCheckpointParser>(*std::move(tensors));
  }

  absl::Status accumulate_status = aggregator_->Accumulate(*parser);
  // Use the "Invalid Argument" error code to detect bad inputs
  if (accumulate_status.code() == absl::StatusCode::kInvalidArgument) {
    LOG(INFO) << "Invalid input skipped";
    *input_status = std::move(accumulate_status);
    return absl::OkStatus();
  }
  // For other bad codes, the session is terminated since we can't guarantee
  // that the aggregator is in a valid state.
  if (!accumulate_status.ok()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to accumulate SQL query results: ",
                     accumulate_status.message()));
  }
  *input_status = absl::OkStatus();
  return absl::OkStatus();
}

absl::StatusOr<CommitResponse> KmsFedSqlSession::Commit(
    CommitRequest commit_request, Context& context) {
  FedSqlContainerCommitConfiguration commit_config;
  if (!commit_request.configuration().UnpackTo(&commit_config)) {
    return absl::InvalidArgumentError(
        "Failed to parse FedSqlContainerCommitConfiguration.");
  }

  if (accumulate_mode_ == AccumulateMode::kOnWrite) {
    // The inputs were aggregated and their range recorded during the Writes,
    // so the commit configuration isn't used. Commit only ends the range.
    pending_range_.reset();
    pending_range_recorded_ = false;
    uncommitted_unique_ids_.clear();
    return ToCommitResponse(absl::OkStatus());
  }

  Interval<uint64_t> range(commit_config.range().start(),
                           commit_config.range().end());

  int num_committed = uncommitted_inputs_.size();
  ABSL_ASSIGN_OR_RETURN(
      std::vector<absl::Status> ignored_errors,
      CommitRowsGroupingByInput(std::move(uncommitted_inputs_), range));
  num_committed -= ignored_errors.size();

  if (num_committed > 0 &&
      !range_tracker_.AddRange(commit_config.range().start(),
                               commit_config.range().end())) {
    return absl::FailedPreconditionError(
        "Failed to commit due to conflicting ranges");
  }

  uncommitted_inputs_.clear();
  uncommitted_unique_ids_.clear();
  return ToCommitResponse(absl::OkStatus(), num_committed, ignored_errors);
}

// Runs the requested finalization operation and write the uncompressed result
// to the stream. After finalization, the session state is no longer mutable.
//
// Any errors in HandleFinalize kill the stream, since the stream can no
// longer be modified after the Finalize call.
absl::StatusOr<FinalizeResponse> KmsFedSqlSession::Finalize(
    FinalizeRequest request, BlobMetadata input_metadata, Context& context) {
  FedSqlContainerFinalizeConfiguration finalize_config;
  if (!request.configuration().UnpackTo(&finalize_config)) {
    return absl::InvalidArgumentError(
        "Failed to parse FedSqlContainerFinalizeConfiguration.");
  }
  if (!aggregator_) {
    return absl::FailedPreconditionError("The aggregator is already released.");
  }

  switch (finalize_config.type()) {
    case FINALIZATION_TYPE_SERIALIZE: {
      return Serialize(context);
    }
    case FINALIZATION_TYPE_PARTITION: {
      return Partition(context, finalize_config.num_partitions());
    }
    case FINALIZATION_TYPE_REPORT_PARTITION: {
      return ReportPartition(context);
    }
    case FINALIZATION_TYPE_SERIALIZE_PRIVATE_STATE: {
      return SerializePrivateState(context);
    }
    case FINALIZATION_TYPE_REPORT_PRIVATE_STATE: {
      return ReportPrivateState(context);
    }
    case FINALIZATION_TYPE_REPORT_AUTOTUNING_PARAMS: {
      return ReportAutotuningParams(context);
    }
    default:
      return absl::InvalidArgumentError(
          "Finalize configuration must specify the finalization type.");
  }
}

absl::StatusOr<fcp::confidentialcompute::FinalizeResponse>
KmsFedSqlSession::Serialize(Context& context) {
  // Serialize the aggregator and bundle it with the range tracker.
  ABSL_ASSIGN_OR_RETURN(std::string serialized_data,
                        std::move(*aggregator_).Serialize());
  aggregator_.reset();
  std::string bundled_data =
      BundleRangeTracker(std::move(serialized_data), range_tracker_);
  if (!context.EmitEncrypted(/* reencryption_key_index*/ 0,
                             std::move(bundled_data))) {
    return absl::InternalError("Failed to emit encrypted result.");
  }

  return FinalizeResponse{};
}

absl::StatusOr<fcp::confidentialcompute::FinalizeResponse>
KmsFedSqlSession::SerializePrivateState(Context& context) {
  std::string serialized_private_state =
      partition_private_state_.SerializeAsString();
  if (!context.EmitEncrypted(/* reencryption_key_index*/ 1,
                             std::move(serialized_private_state))) {
    return absl::InternalError(
        "Failed to emit encrypted serialized private state.");
  }

  return FinalizeResponse{};
}

absl::StatusOr<fcp::confidentialcompute::FinalizeResponse>
KmsFedSqlSession::Partition(Context& context, uint64_t num_partitions) {
  if (!max_output_partitions_.has_value()) {
    return absl::InvalidArgumentError(
        "max_output_partitions_ is not set for this session.");
  }

  if (num_partitions > max_output_partitions_) {
    return absl::InvalidArgumentError(
        absl::StrCat("Number of partitions requested (", num_partitions,
                     ") exceeds the maximum allowed (",
                     max_output_partitions_.value(), ")."));
  }

  if (num_partitions == 0) {
    return absl::InvalidArgumentError(
        "Number of partitions must be greater than zero.");
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<std::string> partitions,
                        std::move(*aggregator_).Partition(num_partitions));
  aggregator_.reset();
  CHECK(partitions.size() == num_partitions);
  for (int i = 0; i < num_partitions; ++i) {
    range_tracker_.SetPartitionIndex(i);
    std::string bundled_partition =
        BundleRangeTracker(std::move(partitions[i]), range_tracker_);
    FedSqlContainerPartitionedOutputConfiguration partition_config;
    partition_config.set_partition_index(i);
    ::google::protobuf::Any config;
    config.PackFrom(partition_config);
    if (!context.EmitEncrypted(
            /* reencryption_key_index*/ 0,
            KV(std::move(config), std::move(bundled_partition)))) {
      return absl::InternalError("Failed to emit encrypted partition result.");
    }
  }

  return FinalizeResponse{};
}

absl::Status KmsFedSqlSession::ValidateAggregationWindow(
    const RangeTracker& range_tracker) const {
  auto agg_window = range_tracker.GetAggregationWindow();
  if (agg_window.has_value()) {
    uint64_t window_duration_seconds = agg_window->end() - agg_window->start();
    uint64_t window_duration_minutes = window_duration_seconds / 60;
    if (window_duration_minutes < min_agg_window_minutes_) {
      return absl::FailedPreconditionError(
          absl::StrCat("Aggregation window duration (", window_duration_minutes,
                       " minutes) is less than the minimum required (",
                       min_agg_window_minutes_, " minutes)."));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<fcp::confidentialcompute::FinalizeResponse>
KmsFedSqlSession::ReportPartition(Context& context) {
  // Produce the final report.
  ABSL_ASSIGN_OR_RETURN(absl::Cord checkpoint, BuildReport());
  // If there is unlimited budget, emit an unencrypted result
  // since budget tracking is not required.
  if (private_state_->budget.HasUnlimitedBudget()) {
    if (!context.EmitUnencrypted(std::string(checkpoint.Flatten()))) {
      return absl::InternalError(
          "Failed to emit unencrypted result"
          " for the partition.");
    }
    return FinalizeResponse{};
  }

  // Otherwise, encrypt the result and return a release token for
  // the partition. This release token will be unwrapped by the next
  // stage of the worker when merging the range tracker state.
  std::string release_token;
  if (!context.EmitReleasable(
          /* reencryption_key_index*/ 1, std::string(checkpoint.Flatten()),
          std::nullopt, range_tracker_.SerializeAsString(), release_token)) {
    return absl::InternalError("Failed to emit releasable partition result.");
  }
  FinalizeResponse response;
  *response.mutable_release_token() = std::move(release_token);
  return response;
}

absl::StatusOr<fcp::confidentialcompute::FinalizeResponse>
KmsFedSqlSession::ReportPrivateState(Context& context) {
  // Try merging the consumed_tracker with the partition_private_state_.
  // This will fail if there are overlapping ranges.
  if (!private_state_->consumed_tracker.Merge(
          partition_private_state_.GetKeysOrAggWindow(),
          partition_private_state_.GetRanges(),
          partition_private_state_.GetExpiredKeys())) {
    return absl::FailedPreconditionError(
        "Conflicting ranges between autotuning and aggregation.");
  }

  // Validate the aggregation window meets the minimum duration constraint.
  ABSL_RETURN_IF_ERROR(
      ValidateAggregationWindow(private_state_->consumed_tracker));

  // Update the private state
  ABSL_RETURN_IF_ERROR(
      private_state_->budget.UpdateBudget(private_state_->consumed_tracker));

  // Produce the finalized private state.
  FedSqlContainerPartitionedOutputFinalizedState finalized_state;
  for (const auto& [id, symmetric_key] :
       partition_private_state_.GetSymmetricKeys()) {
    auto* entry = finalized_state.add_keys();
    entry->set_partition_index(id);
    entry->set_symmetric_key(symmetric_key);
  }
  // Release the autotuning data if there is any.
  if (!private_state_->autotuning_data_to_release.empty()) {
    finalized_state.set_auto_tuning_data(
        private_state_->autotuning_data_to_release);
  }

  // Emit the final encrypted result.
  std::string release_token;
  if (!context.EmitReleasable(
          /* reencryption_key_index*/ 2, finalized_state.SerializeAsString(),
          private_state_->initial_state,
          private_state_->budget.SerializeAsString(), release_token)) {
    return absl::InternalError("Failed to emit releasable final result.");
  }

  FinalizeResponse response;
  *response.mutable_release_token() = std::move(release_token);
  return response;
}

absl::StatusOr<fcp::confidentialcompute::FinalizeResponse>
KmsFedSqlSession::ReportAutotuningParams(Context& context) {
  // This is a hybrid between Report and Serialize:
  // - The result is reported from the aggregator, similar to Report.
  // - The RangeTracker is bundled with the result, as in Serialize.
  // - The combined result is emitted temporarily encrypted as in Serialize.
  ABSL_ASSIGN_OR_RETURN(absl::Cord checkpoint, BuildReport());
  absl::Cord bundled_data =
      BundleAny(range_tracker_.Serialize(), std::move(checkpoint));

  if (!context.EmitEncrypted(/* reencryption_key_index*/ 0,
                             std::string(std::move(bundled_data)))) {
    return absl::InternalError("Failed to emit encrypted result.");
  }

  return FinalizeResponse{};
}

absl::StatusOr<absl::Cord> KmsFedSqlSession::BuildReport() {
  if (!aggregator_->CanReport()) {
    return absl::FailedPreconditionError(
        "The aggregation can't be completed due to failed "
        "preconditions.");
  }
  // Fail if there were no valid inputs, as this likely indicates some
  // issue with configuration of the overall workload.
  if (range_tracker_.GetRanges().empty()) {
    return absl::InvalidArgumentError(
        "The aggregation can't be successfully completed because no "
        "inputs were aggregated.\n"
        "This may be because inputs were ignored due to an earlier "
        "error.");
  }

  // Extract unencrypted checkpoint from the aggregator.
  FederatedComputeCheckpointBuilderFactory builder_factory;
  std::unique_ptr<CheckpointBuilder> checkpoint_builder =
      builder_factory.Create();
  ABSL_RETURN_IF_ERROR(aggregator_->Report(*checkpoint_builder));
  aggregator_.reset();
  ABSL_ASSIGN_OR_RETURN(absl::Cord checkpoint, checkpoint_builder->Build());
  return checkpoint;
}

absl::StatusOr<ConfigureResponse> KmsFedSqlSession::Configure(
    ConfigureRequest request, Context& context) {
  SqlQuery sql_query;
  if (!request.configuration().UnpackTo(&sql_query)) {
    return absl::InvalidArgumentError("SQL configuration cannot be unpacked.");
  }
  if (sql_query.database_schema().table_size() != 1) {
    return absl::InvalidArgumentError(
        "SQL query input or output schema does not contain exactly "
        "one table schema.");
  }
  if (sql_query.database_schema().table(0).column_size() == 0) {
    return absl::InvalidArgumentError("SQL query input schema has no columns.");
  }
  if (sql_configuration_ != std::nullopt) {
    return absl::FailedPreconditionError(
        "Session can only be configured once.");
  }

  sql_configuration_.emplace(
      SqlConfiguration{std::move(sql_query.raw_sql()),
                       std::move(sql_query.database_schema().table(0)),
                       std::move(sql_query.output_columns())});

  return ConfigureResponse{};
}
}  // namespace confidential_federated_compute::fed_sql
