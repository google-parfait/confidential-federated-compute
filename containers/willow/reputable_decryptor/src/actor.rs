// Copyright 2026 The Trusted Computations Platform Authors.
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

use crate::apps::willow::reputable_decryptor::service::{
    DecryptionEvent, ReputableDecryptorConfig, ReputableDecryptorEvent, ReputableDecryptorSnapshot,
    SetupEvent, reputable_decryptor_event,
};
use crate::decryptor::{ReputableDecryptorState, convert_from_prost, convert_to_prost};
use crate::secure_aggregation::willow::{
    AggregationConfigProto, CreateSetupContributionRequest, PartialDecryptionRequest,
    ReputableDecryptorRequest, ReputableDecryptorResponse, ReputableDecryptorStatus,
    SetupContribution, VerifyKeyContributionsRequest, reputable_decryptor_request,
    reputable_decryptor_response,
};
use ahe_traits::AheBase;
use alloc::boxed::Box;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use decryptor::{Decryptor, DecryptorState};
use micro_rpc::StatusCode;
use oak_proto_rust::oak::attestation::v1::{
    ApplicationLayerReferenceValues, BinaryReferenceValue, InsecureReferenceValues,
    KernelBinaryReferenceValue, KernelLayerReferenceValues, OakRestrictedKernelReferenceValues,
    ReferenceValues, RootLayerReferenceValues, SkipVerification, TextReferenceValue,
    binary_reference_value, kernel_binary_reference_value, reference_values, text_reference_value,
};
use prng_traits::SecurePrng;
use prost::{Message, bytes::Bytes};
use proto_serialization_traits::{FromProto, ToProto};
use shell_kahe::ShellKahe;
use shell_vahe::ShellVahe;
use slog::{debug, warn};
use status::{self, StatusError};
use tcp_runtime::model::{
    Actor, ActorCommand, ActorContext, ActorError, ActorEvent, ActorEventContext, CommandOutcome,
    EventOutcome,
};

/// Replicated system actor wrapping the `ReputableDecryptor` for safe
/// deployment inside TCP enclaves.
pub struct ReputableDecryptorActor {
    reference_values: ReferenceValues,
    context: Option<Box<dyn ActorContext>>,
    state: ReputableDecryptorState,
}

impl Default for ReputableDecryptorActor {
    fn default() -> Self {
        Self::new()
    }
}

impl ReputableDecryptorActor {
    pub fn new() -> Self {
        let skip = BinaryReferenceValue {
            r#type: Some(binary_reference_value::Type::Skip(SkipVerification::default())),
        };
        Self::new_with_reference_values(ReferenceValues {
            r#type: Some(reference_values::Type::OakRestrictedKernel(
                OakRestrictedKernelReferenceValues {
                    root_layer: Some(RootLayerReferenceValues {
                        insecure: Some(InsecureReferenceValues::default()),
                        ..Default::default()
                    }),
                    kernel_layer: Some(KernelLayerReferenceValues {
                        kernel: Some(KernelBinaryReferenceValue {
                            r#type: Some(kernel_binary_reference_value::Type::Skip(
                                SkipVerification::default(),
                            )),
                        }),
                        kernel_cmd_line_text: Some(TextReferenceValue {
                            r#type: Some(text_reference_value::Type::Skip(
                                SkipVerification::default(),
                            )),
                        }),
                        init_ram_fs: Some(skip.clone()),
                        memory_map: Some(skip.clone()),
                        acpi: Some(skip.clone()),
                    }),
                    application_layer: Some(ApplicationLayerReferenceValues {
                        binary: Some(skip.clone()),
                        configuration: Some(skip.clone()),
                    }),
                },
            )),
        })
    }

    pub fn new_with_reference_values(reference_values: ReferenceValues) -> Self {
        ReputableDecryptorActor {
            reference_values,
            context: None,
            state: ReputableDecryptorState::default(),
        }
    }

    fn get_context(&mut self) -> &mut dyn ActorContext {
        self.context.as_mut().expect("Context is initialized").as_mut()
    }

    fn command_err(
        &mut self,
        correlation_id: u64,
        code: i32,
        message: String,
    ) -> Result<CommandOutcome, ActorError> {
        Ok(CommandOutcome::with_command(ActorCommand::with_header(
            correlation_id,
            &ReputableDecryptorResponse {
                msg: Some(reputable_decryptor_response::Msg::Error(ReputableDecryptorStatus {
                    code,
                    message,
                })),
            },
        )))
    }

    fn event_err(
        &mut self,
        correlation_id: u64,
        code: i32,
        message: String,
    ) -> Result<EventOutcome, ActorError> {
        Ok(EventOutcome::with_command(ActorCommand::with_header(
            correlation_id,
            &ReputableDecryptorResponse {
                msg: Some(reputable_decryptor_response::Msg::Error(ReputableDecryptorStatus {
                    code,
                    message,
                })),
            },
        )))
    }

    fn create_willow_multi_decryptor(
        &self,
        agg_config: &AggregationConfigProto,
        seed: &[u8],
    ) -> Result<Decryptor<ShellVahe>, (StatusCode, String)> {
        let ahe_config =
            shell_parameters::create_shell_ahe_config(agg_config.max_number_of_decryptors)
                .map_err(|e| {
                    (
                        StatusCode::InvalidArgument,
                        format!("failed to create Shell AHE config: {:?}", e),
                    )
                })?;
        let vahe = Rc::new(ShellVahe::new(ahe_config, &agg_config.key_id).map_err(|e| {
            (StatusCode::Internal, format!("failed to initialize ShellVahe: {:?}", e))
        })?);
        let prng_seed = shell_prng_seed_from_bytes(seed)
            .map_err(|e| (StatusCode::Internal, format!("failed to derive PRNG seed: {:?}", e)))?;
        let prng = core::cell::RefCell::new(
            <<ShellVahe as ahe_traits::AheBase>::Rng as prng_traits::SecurePrng>::create(
                &prng_seed,
            )
            .map_err(|e| (StatusCode::Internal, format!("failed to create prng: {:?}", e)))?,
        );
        Ok(Decryptor { vahe, prng })
    }

    /// Helper to dynamically and deterministically generate a setup
    /// contribution (containing public key share and ZK relation proof) on
    /// the fly from a compact stored PRNG seed and session
    /// `AggregationConfigProto`.
    ///
    /// This is used both to fulfill duplicate/idempotent client requests and by
    /// the leader replica when committing a setup event.
    fn generate_setup_contribution(
        &self,
        agg_config: &AggregationConfigProto,
        prng_seed: &[u8],
    ) -> Result<SetupContribution, (StatusCode, String)> {
        let decryptor = self.create_willow_multi_decryptor(agg_config, prng_seed)?;
        let mut decryptor_state = DecryptorState::default();
        let setup_contrib =
            decryptor.create_setup_contribution(&mut decryptor_state).map_err(|e| {
                (StatusCode::Internal, format!("failed to create setup contribution: {:?}", e))
            })?;
        let pb_proto = setup_contrib.to_proto(&decryptor).map_err(|e| {
            (
                StatusCode::Internal,
                format!("failed to convert setup contribution to proto: {:?}", e),
            )
        })?;
        convert_to_prost(&pb_proto).map_err(|e| {
            (
                StatusCode::Internal,
                format!("failed to convert setup contribution to prost: {:?}", e),
            )
        })
    }

    fn process_create_setup_contribution_command(
        &mut self,
        correlation_id: u64,
        req: CreateSetupContributionRequest,
    ) -> Result<CommandOutcome, ActorError> {
        let agg_config = match extract_aggregation_config(&req.aggregation_config) {
            Ok(cfg) => cfg,
            Err((code, msg)) => return self.command_err(correlation_id, code as i32, msg),
        };

        // Validate AHE parameters before emitting a Raft event.
        if let Err(e) =
            shell_parameters::create_shell_ahe_config(agg_config.max_number_of_decryptors)
        {
            return self.command_err(
                correlation_id,
                StatusCode::InvalidArgument as i32,
                format!("invalid aggregation_config: {:?}", e),
            );
        }

        let key_id = &agg_config.key_id;

        // Return on-demand regenerated contribution if we already have the
        // seed.
        if let Some(state) = self.state.decryptor_states.get(key_id) {
            if !aggregation_configs_match(&state.aggregation_config, agg_config) {
                return self.command_err(
                    correlation_id,
                    StatusCode::InvalidArgument as i32,
                    format!(
                        "aggregation_config does not match existing key_id {}",
                        format_key_id(key_id)
                    ),
                );
            }
            match self.generate_setup_contribution(&state.aggregation_config, &state.prng_seed) {
                Ok(prost_contrib) => {
                    return Ok(CommandOutcome::with_command(ActorCommand::with_header(
                        correlation_id,
                        &ReputableDecryptorResponse {
                            msg: Some(reputable_decryptor_response::Msg::CreateSetupContribution(
                                prost_contrib,
                            )),
                        },
                    )));
                }
                Err((code, msg)) => return self.command_err(correlation_id, code as i32, msg),
            }
        }

        // Leader samples key generation randomness to keep replicas in sync.
        let prng_seed = rand::random::<[u8; 32]>().to_vec();

        let event = ReputableDecryptorEvent {
            event: Some(reputable_decryptor_event::Event::SetupEvent(SetupEvent {
                key_id: key_id.clone(),
                prng_seed,
                aggregation_config: Some(agg_config.clone()),
            })),
        };

        Ok(CommandOutcome::with_event(ActorEvent::with_proto(correlation_id, &event)))
    }

    fn process_create_setup_contribution_event(
        &mut self,
        context: ActorEventContext,
        correlation_id: u64,
        event: SetupEvent,
    ) -> Result<EventOutcome, ActorError> {
        let Some(agg_config) = event.aggregation_config else {
            if context.owned {
                return self.event_err(
                    correlation_id,
                    StatusCode::Internal as i32,
                    "missing aggregation_config in SetupEvent".to_string(),
                );
            }
            return Ok(EventOutcome::with_none());
        };

        // All consensus replicas persist ONLY the 32-byte seed and session
        // AggregationConfigProto in their state, avoiding the overhead of
        // replicating or storing large polynomial-based keys.
        let (key_state, _) = self.state.get_or_insert_key_state(
            &event.key_id,
            event.prng_seed.clone(),
            agg_config.clone(),
        );

        // Only the leader replica (context.owned is true) needs to generate the
        // key pair on the fly to return the response to the client.
        if !context.owned {
            return Ok(EventOutcome::with_none());
        }

        let seed = key_state.prng_seed.clone();
        let stored_config = key_state.aggregation_config.clone();
        if !aggregation_configs_match(&stored_config, &agg_config) {
            return self.event_err(
                correlation_id,
                StatusCode::InvalidArgument as i32,
                format!(
                    "aggregation_config does not match stored key_id {}",
                    format_key_id(&event.key_id)
                ),
            );
        }
        match self.generate_setup_contribution(&stored_config, &seed) {
            Ok(prost_contrib) => Ok(EventOutcome::with_command(ActorCommand::with_header(
                correlation_id,
                &ReputableDecryptorResponse {
                    msg: Some(reputable_decryptor_response::Msg::CreateSetupContribution(
                        prost_contrib,
                    )),
                },
            ))),
            Err((code, msg)) => self.event_err(correlation_id, code as i32, msg),
        }
    }

    fn process_handle_partial_decryption_request_command(
        &mut self,
        correlation_id: u64,
        req: PartialDecryptionRequest,
    ) -> Result<CommandOutcome, ActorError> {
        let agg_config = match extract_aggregation_config(&req.aggregation_config) {
            Ok(cfg) => cfg,
            Err((code, msg)) => return self.command_err(correlation_id, code as i32, msg),
        };

        if req.partial_dec_ciphertext.is_none() {
            return self.command_err(
                correlation_id,
                StatusCode::InvalidArgument as i32,
                "missing partial_dec_ciphertext field".to_string(),
            );
        }

        let key_id = &agg_config.key_id;
        let Some(state) = self.state.decryptor_states.get(key_id) else {
            return self.command_err(
                correlation_id,
                StatusCode::FailedPrecondition as i32,
                format!("key_id {} not found", format_key_id(key_id)),
            );
        };

        if !aggregation_configs_match(&state.aggregation_config, agg_config) {
            return self.command_err(
                correlation_id,
                StatusCode::InvalidArgument as i32,
                format!(
                    "aggregation_config does not match stored key_id {}",
                    format_key_id(key_id)
                ),
            );
        }

        let event = ReputableDecryptorEvent {
            event: Some(reputable_decryptor_event::Event::DecryptionEvent(DecryptionEvent {
                key_id: key_id.clone(),
                partial_decryption_request: Some(req),
            })),
        };

        Ok(CommandOutcome::with_event(ActorEvent::with_proto(correlation_id, &event)))
    }

    fn process_handle_partial_decryption_event(
        &mut self,
        context: ActorEventContext,
        correlation_id: u64,
        event: DecryptionEvent,
    ) -> Result<EventOutcome, ActorError> {
        let key_id = &event.key_id;

        let key_state = match self.state.decryptor_states.remove(key_id) {
            Some(s) => s,
            None => {
                if context.owned {
                    return self.event_err(
                        correlation_id,
                        StatusCode::FailedPrecondition as i32,
                        format!(
                            "key_id {} not found or already used for decryption",
                            format_key_id(key_id)
                        ),
                    );
                }
                return Ok(EventOutcome::with_none());
            }
        };

        if !context.owned {
            return Ok(EventOutcome::with_none());
        }

        let run = || -> Result<ReputableDecryptorResponse, (StatusCode, String)> {
            let req_msg = event.partial_decryption_request.as_ref().ok_or((
                StatusCode::InvalidArgument,
                "missing partial_decryption_request field".to_string(),
            ))?;
            let req_msg_pb: messages_rust_proto::PartialDecryptionRequest =
                convert_from_prost(req_msg).map_err(|e| {
                    (
                        StatusCode::InvalidArgument,
                        format!("failed to convert partial decryption request from prost: {:?}", e),
                    )
                })?;
            let decryptor = self.create_willow_multi_decryptor(
                &key_state.aggregation_config,
                &key_state.prng_seed,
            )?;
            let high_level_req =
                messages::PartialDecryptionRequest::<ShellVahe>::from_proto(req_msg_pb, &decryptor)
                    .map_err(|e| {
                        (
                            StatusCode::InvalidArgument,
                            format!(
                                "failed to parse partial decryption request from proto: {:?}",
                                e
                            ),
                        )
                    })?;
            let mut decryptor_state = DecryptorState::default();
            decryptor.create_setup_contribution(&mut decryptor_state).map_err(|e| {
                (StatusCode::Internal, format!("failed to regenerate setup contribution: {:?}", e))
            })?;
            let response = decryptor
                .handle_partial_decryption_request::<ShellKahe>(
                    high_level_req,
                    None,
                    &mut decryptor_state,
                )
                .map_err(|e| {
                    (
                        StatusCode::Internal,
                        format!("failed to handle partial decryption request: {:?}", e),
                    )
                })?;
            let pb_response = response.to_proto((&decryptor, None)).map_err(|e| {
                (StatusCode::Internal, format!("failed to convert response to proto: {:?}", e))
            })?;
            let prost_response = convert_to_prost(&pb_response).map_err(|e| {
                (StatusCode::Internal, format!("failed to convert response to prost: {:?}", e))
            })?;
            Ok(ReputableDecryptorResponse {
                msg: Some(reputable_decryptor_response::Msg::HandlePartialDecryptionRequest(
                    prost_response,
                )),
            })
        };
        match run() {
            Ok(resp) => {
                Ok(EventOutcome::with_command(ActorCommand::with_header(correlation_id, &resp)))
            }
            Err((code, msg)) => self.event_err(correlation_id, code as i32, msg),
        }
    }

    fn process_verify_and_aggregate_key_contributions_command(
        &mut self,
        correlation_id: u64,
        req: VerifyKeyContributionsRequest,
    ) -> Result<CommandOutcome, ActorError> {
        let run = || -> Result<ReputableDecryptorResponse, (StatusCode, String)> {
            let agg_config = extract_aggregation_config(&req.aggregation_config)?;
            let key_id = &agg_config.key_id;
            let state = self.state.decryptor_states.get(key_id).ok_or_else(|| {
                (
                    StatusCode::FailedPrecondition,
                    format!("key_id {} not found", format_key_id(key_id)),
                )
            })?;
            if !aggregation_configs_match(&state.aggregation_config, agg_config) {
                return Err((
                    StatusCode::InvalidArgument,
                    format!(
                        "aggregation_config does not match stored key_id {}",
                        format_key_id(key_id)
                    ),
                ));
            }
            let decryptor =
                self.create_willow_multi_decryptor(&state.aggregation_config, &state.prng_seed)?;
            let inner_req_pb: messages_rust_proto::VerifyKeyContributionsRequest =
                convert_from_prost(&req).map_err(|e| {
                    (
                        StatusCode::InvalidArgument,
                        format!(
                            "failed to convert verify key contributions request from prost: {:?}",
                            e
                        ),
                    )
                })?;
            let high_level_req = messages::VerifyKeyContributionsRequest::<ShellVahe>::from_proto(
                inner_req_pb,
                &decryptor,
            )
            .map_err(|e| {
                (
                    StatusCode::InvalidArgument,
                    format!("failed to parse verify key contributions request from proto: {:?}", e),
                )
            })?;
            let aggregated_pk =
                decryptor.verify_and_aggregate_key_contributions(high_level_req).map_err(|e| {
                    let status_code = match e.code() {
                        status::StatusErrorCode::INVALID_ARGUMENT => StatusCode::InvalidArgument,
                        status::StatusErrorCode::FAILED_PRECONDITION => {
                            StatusCode::FailedPrecondition
                        }
                        _ => StatusCode::Internal,
                    };
                    (
                        status_code,
                        format!("failed to verify and aggregate key contributions: {:?}", e),
                    )
                })?;
            let pb_pk = aggregated_pk.to_proto(decryptor.vahe.as_ref()).map_err(|e| {
                (StatusCode::Internal, format!("failed to convert public key to proto: {:?}", e))
            })?;
            let prost_pk = convert_to_prost(&pb_pk).map_err(|e| {
                (StatusCode::Internal, format!("failed to convert public key to prost: {:?}", e))
            })?;
            Ok(ReputableDecryptorResponse {
                msg: Some(reputable_decryptor_response::Msg::VerifyAndAggregateKeyContributions(
                    prost_pk,
                )),
            })
        };

        match run() {
            Ok(resp) => {
                Ok(CommandOutcome::with_command(ActorCommand::with_header(correlation_id, &resp)))
            }
            Err((code, msg)) => self.command_err(correlation_id, code as i32, msg),
        }
    }
}

impl Actor for ReputableDecryptorActor {
    fn on_init(&mut self, context: Box<dyn ActorContext>) -> Result<(), ActorError> {
        self.context = Some(context);
        let config = ReputableDecryptorConfig::decode(self.get_context().config().as_ref())
            .map_err(|_| ActorError::ConfigLoading)?;
        if config.max_number_of_keys < 0 {
            return Err(ActorError::ConfigLoading);
        }
        if config.max_number_of_keys > 0 {
            self.state.max_number_of_decryptor_states = config.max_number_of_keys as usize;
        }
        Ok(())
    }

    fn on_shutdown(&mut self) {}

    fn on_save_snapshot(&mut self) -> Result<Bytes, ActorError> {
        let snapshot = self.state.save_snapshot().map_err(|_| ActorError::Internal)?;
        Ok(snapshot.encode_to_vec().into())
    }

    fn on_load_snapshot(&mut self, snapshot_bytes: Bytes) -> Result<(), ActorError> {
        debug!(self.get_context().logger(), "Loading snapshot");

        let snapshot = ReputableDecryptorSnapshot::decode(snapshot_bytes)
            .map_err(|_| ActorError::SnapshotLoading)?;

        self.state.load_snapshot(snapshot).map_err(|_| ActorError::SnapshotLoading)?;

        Ok(())
    }

    fn on_process_command(
        &mut self,
        command: Option<ActorCommand>,
    ) -> Result<CommandOutcome, ActorError> {
        if command.is_none() {
            return Ok(CommandOutcome::with_none());
        }
        let command = command.unwrap();

        let request = ReputableDecryptorRequest::decode(command.header).map_err(|error| {
            warn!(
                self.get_context().logger(),
                "ReputableDecryptorActor: request cannot be parsed: {}", error
            );
            ActorError::Internal
        })?;

        debug!(
            self.get_context().logger(),
            "ReputableDecryptorActor: handling {} command",
            request_name(&request)
        );

        if !self.get_context().leader() {
            warn!(
                self.get_context().logger(),
                "ReputableDecryptorActor: command {} rejected: not a leader",
                request_name(&request)
            );
            return self.command_err(
                command.correlation_id,
                StatusCode::FailedPrecondition as i32,
                "Node is not the leader".to_string(),
            );
        }

        match request.msg {
            Some(reputable_decryptor_request::Msg::CreateSetupContribution(req)) => {
                self.process_create_setup_contribution_command(command.correlation_id, req)
            }
            Some(reputable_decryptor_request::Msg::HandlePartialDecryptionRequest(req)) => {
                self.process_handle_partial_decryption_request_command(command.correlation_id, req)
            }
            Some(reputable_decryptor_request::Msg::VerifyAndAggregateKeyContributions(req)) => self
                .process_verify_and_aggregate_key_contributions_command(
                    command.correlation_id,
                    req,
                ),
            _ => {
                warn!(
                    self.get_context().logger(),
                    "ReputableDecryptorActor: unknown request {:?}", request
                );
                self.command_err(
                    command.correlation_id,
                    StatusCode::InvalidArgument as i32,
                    format!("ReputableDecryptorActor: unknown request {:?}", request),
                )
            }
        }
    }

    fn on_apply_event(
        &mut self,
        context: ActorEventContext,
        event: ActorEvent,
    ) -> Result<EventOutcome, ActorError> {
        let dec_event = ReputableDecryptorEvent::decode(event.contents).map_err(|error| {
            warn!(
                self.get_context().logger(),
                "ReputableDecryptorActor: event cannot be parsed: {}", error
            );
            ActorError::Internal
        })?;

        debug!(
            self.get_context().logger(),
            "ReputableDecryptorActor: applying {} event",
            event_name(&dec_event)
        );

        match dec_event.event {
            Some(reputable_decryptor_event::Event::SetupEvent(e)) => {
                self.process_create_setup_contribution_event(context, event.correlation_id, e)
            }
            Some(reputable_decryptor_event::Event::DecryptionEvent(e)) => {
                self.process_handle_partial_decryption_event(context, event.correlation_id, e)
            }
            _ => {
                warn!(
                    self.get_context().logger(),
                    "ReputableDecryptorActor: unknown event {:?}", dec_event
                );
                self.event_err(
                    event.correlation_id,
                    StatusCode::InvalidArgument as i32,
                    format!("ReputableDecryptorActor: unknown event {:?}", dec_event),
                )
            }
        }
    }

    fn get_reference_values(&self) -> ReferenceValues {
        self.reference_values.clone()
    }
}

fn extract_aggregation_config(
    config: &Option<AggregationConfigProto>,
) -> Result<&AggregationConfigProto, (StatusCode, String)> {
    let agg_config = config.as_ref().ok_or_else(|| {
        (StatusCode::InvalidArgument, "missing aggregation_config field".to_string())
    })?;
    if agg_config.key_id.is_empty() {
        return Err((
            StatusCode::InvalidArgument,
            "missing key_id field in aggregation_config".to_string(),
        ));
    }
    if agg_config.max_number_of_decryptors <= 0 {
        return Err((
            StatusCode::InvalidArgument,
            "max_number_of_decryptors must be positive".to_string(),
        ));
    }
    Ok(agg_config)
}

#[allow(deprecated)]
fn aggregation_configs_match(a: &AggregationConfigProto, b: &AggregationConfigProto) -> bool {
    let AggregationConfigProto {
        key_id: a_key_id,
        max_number_of_decryptors: a_max_decryptors,
        max_decryptor_dropouts: a_max_dropouts,
        max_number_of_clients: a_max_clients,
        vector_configs: a_vectors,
        session_id: _,
    } = a;
    let AggregationConfigProto {
        key_id: b_key_id,
        max_number_of_decryptors: b_max_decryptors,
        max_decryptor_dropouts: b_max_dropouts,
        max_number_of_clients: b_max_clients,
        vector_configs: b_vectors,
        session_id: _,
    } = b;
    a_key_id == b_key_id
        && a_max_decryptors == b_max_decryptors
        && a_max_dropouts == b_max_dropouts
        && a_max_clients == b_max_clients
        && a_vectors == b_vectors
}

fn format_key_id(key_id: &[u8]) -> String {
    key_id.iter().map(|&b| format!("{:02x}", b)).collect()
}

fn request_name(request: &ReputableDecryptorRequest) -> &'static str {
    match request.msg {
        Some(reputable_decryptor_request::Msg::CreateSetupContribution(_)) => {
            "CreateSetupContribution"
        }
        Some(reputable_decryptor_request::Msg::HandlePartialDecryptionRequest(_)) => {
            "HandlePartialDecryptionRequest"
        }
        Some(reputable_decryptor_request::Msg::VerifyAndAggregateKeyContributions(_)) => {
            "VerifyAndAggregateKeyContributions"
        }
        _ => "Unknown",
    }
}

fn event_name(event: &ReputableDecryptorEvent) -> &'static str {
    match event.event {
        Some(reputable_decryptor_event::Event::SetupEvent(_)) => "SetupEvent",
        Some(reputable_decryptor_event::Event::DecryptionEvent(_)) => "DecryptionEvent",
        _ => "Unknown",
    }
}

fn shell_prng_seed_from_bytes(
    bytes: &[u8],
) -> Result<<<ShellVahe as AheBase>::Rng as SecurePrng>::Seed, StatusError> {
    single_thread_hkdf::compute_hkdf(bytes, &[], &[], single_thread_hkdf::seed_length())
}
