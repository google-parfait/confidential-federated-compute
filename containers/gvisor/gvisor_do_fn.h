// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef CONFIDENTIAL_FEDERATED_COMPUTE_CONTAINERS_GVISOR_GVISOR_DO_FN_H_
#define CONFIDENTIAL_FEDERATED_COMPUTE_CONTAINERS_GVISOR_GVISOR_DO_FN_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "containers/fns/fn_factory.h"
#include "fcp/protos/confidentialcompute/gvisor_config.pb.h"
#include "google/protobuf/any.pb.h"

namespace confidential_federated_compute::gvisor {

// Configuration ID of the WriteConfigurationRequest blob that carries the
// customer rootfs layer (a tar).
inline constexpr char kRootfsLayerConfigId[] = "rootfs_layer";

// Runs the program, each time in a fresh sandbox. Tests use a fake.
class ProgramRunner {
 public:
  virtual ~ProgramRunner() = default;

  // Runs the program once with `input` as its stdin and returns its stdout, or
  // std::nullopt if it failed, ran longer than `timeout`, or wrote more than
  // `max_output_bytes`. Thread-safe.
  virtual std::optional<std::string> Run(absl::string_view input,
                                         absl::Duration timeout,
                                         size_t max_output_bytes) = 0;
};

// Creates the factory for the gVisor DoFn, which runs the program with
// `runner` within the limits of `config`.
std::unique_ptr<fns::FnFactory> CreateGvisorDoFnFactory(
    std::shared_ptr<ProgramRunner> runner,
    const fcp::confidentialcompute::GvisorContainerInitializeConfiguration&
        config);

// Creates the factory for the gVisor DoFn.
//
// At initialization, unpacks the rootfs layer passed as the `rootfs_layer`
// configuration blob into an OCI bundle. `configuration` is a
// GvisorContainerInitializeConfiguration, or empty for the default limits.
//
// Each input must be one whole privacy unit, a user session as
// ConstructUserSession emits it: a Federated Compute checkpoint with all the
// unit's records in its string tensor `data`, and the unit's PrivacyIdMetadata
// in its protected metadata. Do() fails any other input.
// For each input, Do() runs the bundle's entrypoint once, in a fresh gVisor
// sandbox (runsc), with the records as a GvisorUnitInput on its stdin. It
// emits one checkpoint per input, encrypted with the first reencryption key,
// whose string tensor `data` holds the outputs of the GvisorUnitOutput that the
// program wrote to its stdout. The checkpoint holds no outputs if the program
// failed, timed out, exceeded a limit, or wrote anything else.
//
// The container never parses the records or the outputs themselves: what the
// bytes mean is up to the program and the stages around this one.
absl::StatusOr<std::unique_ptr<fns::FnFactory>> ProvideGvisorDoFnFactory(
    const google::protobuf::Any& configuration,
    const google::protobuf::Any& config_constraints,
    const fns::WriteConfigurationMap& write_configuration_map);

}  // namespace confidential_federated_compute::gvisor

#endif  // CONFIDENTIAL_FEDERATED_COMPUTE_CONTAINERS_GVISOR_GVISOR_DO_FN_H_
