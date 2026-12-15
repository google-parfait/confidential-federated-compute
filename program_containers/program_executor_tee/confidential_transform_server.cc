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
#include "program_executor_tee/confidential_transform_server.h"

#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/die_if_null.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "containers/blob_metadata.h"
#include "containers/crypto.h"
#include "containers/session.h"
#include "fcp/base/status_converters.h"
#include "fcp/confidentialcompute/crypto.h"
#include "fcp/confidentialcompute/private_state.h"
#include "fcp/protos/confidentialcompute/confidential_transform.grpc.pb.h"
#include "fcp/protos/confidentialcompute/confidential_transform.pb.h"
#include "fcp/protos/confidentialcompute/data_read_write.pb.h"
#include "fcp/protos/confidentialcompute/program_executor_tee_config.pb.h"
#include "google/protobuf/repeated_ptr_field.h"
#include "grpcpp/support/status.h"
#include "program_executor_tee/privacy_units.h"
#include "program_executor_tee/private_state.h"
#include "program_executor_tee/program_context/cc/data_parser.h"
#include "program_executor_tee/python_manager.h"
#include "pybind11_protobuf/native_proto_caster.h"

namespace confidential_federated_compute::program_executor_tee {

using ::fcp::confidential_compute::kPrivateStateConfigId;
using ::fcp::confidentialcompute::BlobMetadata;
using ::fcp::confidentialcompute::FinalizeRequest;
using ::fcp::confidentialcompute::ProgramExecutorTeeConfigConstraints;
using ::fcp::confidentialcompute::ProgramExecutorTeeInitializeConfig;
using ::fcp::confidentialcompute::ReadResponse;
using ::fcp::confidentialcompute::SessionResponse;
using ::fcp::confidentialcompute::WriteRequest;

namespace {

// Checks whether the attested config constraints describe a program over
// sessionized data, returning its positive access budget or std::nullopt for a
// program over uploads. A program is over sessionized data if and only if its
// attested config constraints set min_privacy_unit_window_minutes.
absl::StatusOr<std::optional<uint32_t>> GetSessionizedAccessBudget(
    const ProgramExecutorTeeConfigConstraints& config_constraints) {
  if (config_constraints.min_privacy_unit_window_minutes() == 0) {
    if (config_constraints.has_access_budget()) {
      return absl::FailedPreconditionError(
          "The policy sets access_budget without "
          "min_privacy_unit_window_minutes.");
    }
    return std::nullopt;
  }

  if (!config_constraints.access_budget().has_times() ||
      config_constraints.access_budget().times() == 0) {
    return absl::FailedPreconditionError(
        "Programs over sessionized data require the policy to set a positive, "
        "limited access_budget.");
  }
  return config_constraints.access_budget().times();
}

pybind11::array TensorToPyArray(
    const tensorflow_federated::aggregation::Tensor& tensor) {
  std::vector<ssize_t> shape(tensor.shape().dim_sizes().begin(),
                             tensor.shape().dim_sizes().end());
  switch (tensor.dtype()) {
    case tensorflow_federated::aggregation::DT_INT32: {
      auto data = tensor.AsSpan<int32_t>();
      return pybind11::array_t<int32_t>(shape, data.data());
    }
    case tensorflow_federated::aggregation::DT_INT64: {
      auto data = tensor.AsSpan<int64_t>();
      return pybind11::array_t<int64_t>(shape, data.data());
    }
    case tensorflow_federated::aggregation::DT_FLOAT: {
      auto data = tensor.AsSpan<float>();
      return pybind11::array_t<float>(shape, data.data());
    }
    case tensorflow_federated::aggregation::DT_DOUBLE: {
      auto data = tensor.AsSpan<double>();
      return pybind11::array_t<double>(shape, data.data());
    }
    case tensorflow_federated::aggregation::DT_UINT64: {
      auto data = tensor.AsSpan<uint64_t>();
      return pybind11::array_t<uint64_t>(shape, data.data());
    }
    case tensorflow_federated::aggregation::DT_STRING: {
      auto data = tensor.AsSpan<absl::string_view>();
      pybind11::list list;
      for (const auto& sv : data) {
        list.append(pybind11::bytes(sv.data(), sv.size()));
      }
      return pybind11::array(list).reshape(shape);
    }
    default:
      throw std::runtime_error(
          "Unsupported Tensor DataType for numpy conversion");
  }
}

}  // namespace

PYBIND11_EMBEDDED_MODULE(data_parser, m) {
  pybind11_protobuf::ImportNativeProtoCasters();

  pybind11::class_<Decryptor>(m, "Decryptor");

  pybind11::class_<PrivateState>(m, "PrivateState");

  pybind11::class_<PrivacyUnits>(m, "PrivacyUnits");

  pybind11::class_<oak::crypto::SigningKeyHandle,
                   std::shared_ptr<oak::crypto::SigningKeyHandle>>(
      m, "SigningKeyHandle");

  // String arguments are taken by value: pybind11 converts them from Python
  // into strings that it owns, which are then moved into DataParser. Nothing
  // below refers to Python-owned memory while the GIL is released.
  pybind11::class_<DataParser>(m, "DataParser")
      .def(pybind11::init<Decryptor*, std::string, std::vector<std::string>,
                          std::string, std::string, PrivateState*,
                          std::shared_ptr<oak::crypto::SigningKeyHandle>,
                          const PrivacyUnits*>())
      .def("resolve_blob_id_to_tensor",
           [](DataParser& self, std::string blob_id, std::string key) {
             pybind11::gil_scoped_release release;
             auto tensor =
                 self.ResolveBlobIdToTensor(std::move(blob_id), std::move(key));
             if (!tensor.ok()) {
               throw std::runtime_error("Failed to fetch Tensor: " +
                                        std::string(tensor.status().message()));
             }
             return *tensor;
           })
      .def(
          "resolve_blob_id_to_numpy_dict",
          [](DataParser& self, std::string blob_id) {
            absl::StatusOr<absl::flat_hash_map<
                std::string, tensorflow_federated::aggregation::Tensor>>
                dict_or;
            {
              pybind11::gil_scoped_release release;
              dict_or = self.ResolveBlobIdToDict(std::move(blob_id));
            }
            if (!dict_or.ok()) {
              throw std::runtime_error("Failed to fetch numpy dict: " +
                                       std::string(dict_or.status().message()));
            }
            pybind11::dict result;
            for (const auto& [name, tensor] : *dict_or) {
              result[pybind11::str(name)] = TensorToPyArray(tensor);
            }
            return result;
          })
      // The following bindings release the GIL while they block on signing,
      // encryption, and Write/Read RPCs to the untrusted space, so that other
      // Python threads (e.g. a training loop that releases results in the
      // background) can keep running. This is safe because DataParser
      // serializes these operations, which read and advance the private
      // state, with its own mutex.
      .def(
          "release_unencrypted",
          [](DataParser& self, std::string data, std::string key) {
            absl::Status result =
                self.ReleaseUnencrypted(std::move(data), std::move(key));
            if (!result.ok()) {
              throw std::runtime_error("Failed to release data: " +
                                       std::string(result.message()));
            }
          },
          pybind11::call_guard<pybind11::gil_scoped_release>())
      .def(
          "save_recovery_info",
          [](DataParser& self, std::string recovery_info,
             std::string recovery_key,
             std::vector<std::pair<std::string, std::string>> release_queue) {
            absl::Status result = self.SaveRecoveryInfo(
                std::move(recovery_info), std::move(recovery_key),
                std::move(release_queue));
            if (!result.ok()) {
              throw std::runtime_error("Failed to save recovery info: " +
                                       std::string(result.message()));
            }
          },
          pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("restore_recovery_info",
           [](DataParser& self, std::string recovery_key) -> pybind11::object {
             absl::StatusOr<std::string> result;
             {
               // Not a call_guard: building the Python return value below
               // requires the GIL.
               pybind11::gil_scoped_release release;
               result = self.RestoreRecoveryInfo(std::move(recovery_key));
             }
             if (!result.ok()) {
               if (absl::IsNotFound(result.status())) {
                 return pybind11::none();
               }
               throw std::runtime_error("Failed to restore recovery info: " +
                                        std::string(result.status().message()));
             }
             return pybind11::bytes(*result);
           });
}

absl::StatusOr<fcp::confidentialcompute::ConfigureResponse>
ProgramExecutorTeeSession::Configure(
    fcp::confidentialcompute::ConfigureRequest request, Context& context) {
  return fcp::confidentialcompute::ConfigureResponse();
}

absl::StatusOr<fcp::confidentialcompute::WriteFinishedResponse>
ProgramExecutorTeeSession::Write(fcp::confidentialcompute::WriteRequest request,
                                 std::string unencrypted_data,
                                 Context& context) {
  return absl::UnimplementedError(
      "Writing to a session is not supported in program executor TEE.");
}

absl::StatusOr<fcp::confidentialcompute::CommitResponse>
ProgramExecutorTeeSession::Commit(
    fcp::confidentialcompute::CommitRequest request, Context& context) {
  return absl::UnimplementedError(
      "Committing to a session is not supported in program executor TEE.");
}

absl::StatusOr<fcp::confidentialcompute::FinalizeResponse>
ProgramExecutorTeeSession::Finalize(
    fcp::confidentialcompute::FinalizeRequest request,
    fcp::confidentialcompute::BlobMetadata input_metadata, Context& context) {
  // Define the Python work that should be executed on the python execution
  // thread.
  auto python_task = [this]() {
    // Create a DataParser object bound to the BlobDecryptor pointer.
    std::vector<std::string> escaped_reencryption_keys;
    for (const auto& key : reencryption_keys_) {
      escaped_reencryption_keys.push_back(absl::Base64Escape(key));
    }
    pybind11::list client_ids;
    for (const auto& blob_id : initialize_config_.blob_ids()) {
      client_ids.append(pybind11::bytes(blob_id));
    }
    pybind11::object data_parser_instance =
        pybind11::module::import("data_parser")
            .attr("DataParser")(
                blob_decryptor_, initialize_config_.outgoing_server_address(),
                escaped_reencryption_keys, absl::Base64Escape(kms_public_key_),
                absl::Base64Escape(invocation_id_), private_state_,
                signing_key_handle_, privacy_units_);

    // Load the python function for running the program.
    auto run_program =
        pybind11::module::import(
            "program_executor_tee.program_context.program_runner")
            .attr("run_program");

    // Run the program.
    run_program(get_program_initialize_fn_(),
                pybind11::bytes(initialize_config_.program()), client_ids,
                model_id_to_zip_file_,
                initialize_config_.outgoing_server_address(),
                data_parser_instance.attr("resolve_blob_id_to_tensor"),
                data_parser_instance.attr("resolve_blob_id_to_numpy_dict"),
                data_parser_instance.attr("release_unencrypted"),
                data_parser_instance.attr("save_recovery_info"),
                data_parser_instance.attr("restore_recovery_info"));
  };

  // Submit the work to the python execution queue and wait for the result.
  ABSL_RETURN_IF_ERROR(PythonManager::GetInstance().ExecuteTask(python_task));

  return fcp::confidentialcompute::FinalizeResponse();
}

absl::Status ProgramExecutorTeeConfidentialTransform::InitializePrivateState() {
  auto it = write_configuration_map_.find(kPrivateStateConfigId);
  if (it == write_configuration_map_.end()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Expected '", kPrivateStateConfigId,
                     "' configuration id is not found."));
  }
  const auto& file_path = it->second.file_path;
  std::ifstream file(file_path);
  if (!file.is_open()) {
    return absl::DataLossError(
        absl::StrCat("Failed to open file for reading: ", file_path));
  }
  auto size = std::filesystem::file_size(file_path);
  if (size > 0) {
    std::string private_state(size, '\0');
    file.read(private_state.data(), size);
    ABSL_ASSIGN_OR_RETURN(private_state_,
                          PrivateState::CreatePrivateState(
                              std::move(private_state), sessionized_config_));
  } else {
    ABSL_ASSIGN_OR_RETURN(
        private_state_,
        PrivateState::CreatePrivateState(std::nullopt, sessionized_config_));
  }
  return absl::OkStatus();
}

absl::Status ProgramExecutorTeeConfidentialTransform::StreamInitializeTransform(
    const google::protobuf::Any& configuration,
    const google::protobuf::Any& config_constraints) {
  ProgramExecutorTeeInitializeConfig program_executor_config;
  if (!configuration.UnpackTo(&program_executor_config)) {
    return absl::InvalidArgumentError(
        "Cannot unpack ProgramExecutorTeeInitializeConfig.");
  }
  initialize_config_ = std::move(program_executor_config);

  absl::flat_hash_set<absl::string_view> seen_blob_ids;
  for (const auto& blob_id : initialize_config_.blob_ids()) {
    if (!seen_blob_ids.insert(blob_id).second) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Duplicate blob_id found in initialize_config: ", blob_id));
    }
  }

  worker_bns_addresses_.reserve(
      initialize_config_.worker_bns_addresses().size());
  for (const auto& address : initialize_config_.worker_bns_addresses()) {
    worker_bns_addresses_.push_back(address);
  }

  ProgramExecutorTeeConfigConstraints program_executor_config_constraints;
  if (!config_constraints.UnpackTo(&program_executor_config_constraints)) {
    return absl::InvalidArgumentError(
        "Cannot unpack ProgramExecutorTeeConfigConstraints.");
  }

  if (initialize_config_.program() !=
      program_executor_config_constraints.program()) {
    return absl::FailedPreconditionError(
        "Configured program must match the program specified in the policy.");
  }

  if (!program_executor_config_constraints.worker_reference_values().empty() &&
      absl::Base64Escape(
          initialize_config_.reference_values().SerializeAsString()) !=
          program_executor_config_constraints.worker_reference_values()) {
    return absl::FailedPreconditionError(
        "Configured worker reference values must match the ones specified in "
        "the policy, if any are specified.");
  }

  ABSL_ASSIGN_OR_RETURN(
      std::optional<uint32_t> sessionized_access_budget,
      GetSessionizedAccessBudget(program_executor_config_constraints));

  // The reencryption keys used to re-encrypt the final blobs.
  reencryption_keys_ = GetReencryptionKeys();
  if (reencryption_keys_.size() != kNumEncryptionKeys) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Expected exactly %d re-encryption keys, but got %d",
                        kNumEncryptionKeys, reencryption_keys_.size()));
  }

  if (sessionized_access_budget.has_value()) {
    // Parse and check the privacy units once before any blob is fetched.
    ABSL_ASSIGN_OR_RETURN(Decryptor * decryptor, GetDecryptor());
    ABSL_ASSIGN_OR_RETURN(
        ParsedPrivacyUnits parsed,
        ParsePrivacyUnits(initialize_config_.blob_ids(), *decryptor,
                          program_executor_config_constraints
                              .min_privacy_unit_window_minutes()));
    sessionized_config_ = SessionizedConfig{
        .access_budget = *sessionized_access_budget,
        .window_start_seconds = parsed.run_window.start_seconds,
        .window_end_seconds = parsed.run_window.end_seconds};
    privacy_units_ = std::move(parsed.privacy_units);
  } else {
    sessionized_config_ = std::nullopt;
  }

  return InitializePrivateState();
}

absl::Status AppendBytesToTempFile(std::string& file_path,
                                   std::ios_base::openmode mode,
                                   const absl::Cord& data) {
  // Write or append binary content to file depending on mode.
  std::ofstream temp_file(file_path, mode);
  if (!temp_file.is_open()) {
    return absl::DataLossError(
        absl::StrCat("Failed to open temp file for writing: ", file_path));
  }
  for (absl::string_view chunk : data.Chunks()) {
    temp_file.write(chunk.data(), chunk.size());
  }
  temp_file.close();
  return absl::OkStatus();
}

absl::Status
ProgramExecutorTeeConfidentialTransform::ReadWriteConfigurationRequest(
    const fcp::confidentialcompute::WriteConfigurationRequest&
        write_configuration) {
  std::ios_base::openmode file_open_mode;
  // First request metadata is set for the first WriteConfigurationRequest of a
  // new data blob.
  if (write_configuration.has_first_request_metadata()) {
    // Create a new file.
    file_open_mode = std::ios::binary;
    current_model_id_ =
        write_configuration.first_request_metadata().configuration_id();
    if (write_configuration_map_.find(current_model_id_) !=
        write_configuration_map_.end()) {
      return absl::InvalidArgumentError(
          "Duplicated configuration_id found in WriteConfigurationRequest.");
    }
    // Create new temp files. Temp files are saved as "/tmp/model_1.zip",
    // "/tmp/model_2.zip", etc. Use model_id to distinguish different model
    // file names.
    std::string temp_file_path =
        absl::StrCat("/tmp/", current_model_id_, ".zip");

    LOG(INFO) << "Start writing bytes for model_id: " << current_model_id_
              << " to " << temp_file_path;

    write_configuration_map_[current_model_id_] = WriteConfigurationMetadata{
        .file_path = std::move(temp_file_path),
        .total_size_bytes = static_cast<uint64_t>(
            write_configuration.first_request_metadata().total_size_bytes()),
        .commit = write_configuration.commit()};
  } else {
    // If the current write_configuration is not the first
    // WriteConfigurationRequest of a data blob, append to existing file.
    file_open_mode = std::ios::binary | std::ios::app;
  }

  auto& [current_file_path, current_total_size_bytes, commit] =
      write_configuration_map_[current_model_id_];
  ABSL_RETURN_IF_ERROR(AppendBytesToTempFile(current_file_path, file_open_mode,
                                             write_configuration.data()));
  // Update the commit status of the data blob in write_configuration_map_.
  commit = write_configuration.commit();

  // When it's the last WriteConfigurationRequest of a blob, check the size of
  // the file matches the expectation.
  if (commit) {
    if (std::filesystem::file_size(current_file_path) !=
        current_total_size_bytes) {
      return absl::InvalidArgumentError(
          absl::StrCat("The total size of the data blob does not match "
                       "expected size. Expecting ",
                       current_total_size_bytes, ", got ",
                       std::filesystem::file_size(current_file_path)));
    }
    LOG(INFO) << "Successfully wrote all " << current_total_size_bytes
              << " bytes to " << current_file_path;
  }

  return absl::OkStatus();
}

absl::StatusOr<std::string> ProgramExecutorTeeConfidentialTransform::GetKeyId(
    const fcp::confidentialcompute::BlobMetadata& metadata) {
  return GetKeyIdFromMetadata(metadata);
}

absl::StatusOr<std::unique_ptr<confidential_federated_compute::Session>>
ProgramExecutorTeeConfidentialTransform::CreateSession() {
  // Check that all zipped models passed in through WriteConfigurationRequest
  // are committed and populate model_id_to_zip_file_.
  for (const auto& [model_id, config_metadata] : write_configuration_map_) {
    if (!config_metadata.commit) {
      return absl::InvalidArgumentError(
          absl::StrCat("Model with model_id ", model_id, " is not committed."));
    }
    model_id_to_zip_file_[model_id] = config_metadata.file_path;
  }

  ABSL_ASSIGN_OR_RETURN(Decryptor * blob_decryptor, GetDecryptor());

  auto get_program_initialize_fn =
      [this]() -> std::optional<pybind11::function> {
    return this->GetProgramInitializeFn();
  };

  return std::make_unique<ProgramExecutorTeeSession>(
      initialize_config_, model_id_to_zip_file_, blob_decryptor,
      GetKmsPublicKey(), GetInvocationId(), reencryption_keys_,
      private_state_.get(), GetOakSigningKeyHandle(), get_program_initialize_fn,
      sessionized_config_.has_value() ? &privacy_units_ : nullptr);
}

}  // namespace confidential_federated_compute::program_executor_tee
