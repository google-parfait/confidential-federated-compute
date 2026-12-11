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

extern crate prost;
extern crate tcp_integration;
extern crate tcp_proto;
extern crate willow_committee_selector_service;
extern crate willow_multi_decryptor;
extern crate willow_reputable_decryptor_service;

mod test {
    use prost::Message;
    use prost::bytes::Bytes;
    use tcp_integration::harness::*;
    use tcp_proto::runtime::endpoint::out_message;
    use willow_committee_selector_service::secure_aggregation::willow::{
        CheckCommitteeStatusRequest, CommitteeSelectorRequest, CreateCommitteeRequest,
        committee_selector_request, committee_selector_response, committee_status_response,
    };
    use willow_multi_decryptor::MultiDecryptorActor;
    use willow_multi_decryptor::multi_decryptor::service::{
        MultiDecryptorConfig, MultiDecryptorRequest, MultiDecryptorResponse,
        multi_decryptor_request, multi_decryptor_response,
    };
    use willow_reputable_decryptor_service::secure_aggregation::willow::{
        AggregationConfigProto, CreateSetupContributionRequest, ReputableDecryptorRequest,
        reputable_decryptor_request, reputable_decryptor_response,
    };

    fn advance_until_response(
        cluster: &mut FakeCluster<MultiDecryptorActor>,
    ) -> MultiDecryptorResponse {
        let mut multi_decryptor_response: Option<MultiDecryptorResponse> = None;
        let _response_messages =
            cluster.advance_until(&mut |envelope_out| match &envelope_out.msg {
                Some(out_message::Msg::DeliverAppMessage(message)) => {
                    let response =
                        MultiDecryptorResponse::decode(message.message_header.as_ref()).unwrap();
                    multi_decryptor_response = Some(response);
                    true
                }
                _ => false,
            });

        assert!(multi_decryptor_response.is_some());
        multi_decryptor_response.unwrap()
    }

    #[test]
    fn test_multi_decryptor_actor_routing() {
        let config = MultiDecryptorConfig {
            max_number_of_committees: 128,
            max_number_of_decryptors: 0,
            max_number_of_keys: 100,
        };
        let mut config_bytes = Vec::new();
        config.encode(&mut config_bytes).unwrap();
        let mut cluster = FakeCluster::new(config_bytes.into());

        // Construct MultiDecryptorActor with insecure reference values.
        let actor = MultiDecryptorActor::new_insecure();
        cluster.start_node(1, true, actor);
        cluster.advance_until_elected_leader(None);
        assert_eq!(cluster.leader_id(), 1);

        // 1. Test Committee Selector Request.
        let cs_request = CommitteeSelectorRequest {
            msg: Some(committee_selector_request::Msg::CreateCommittee(CreateCommitteeRequest {
                committee_id: 123,
            })),
        };
        let multi_decryptor_request_cs = MultiDecryptorRequest {
            msg: Some(multi_decryptor_request::Msg::CommitteeSelector(cs_request)),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            1,
            multi_decryptor_request_cs.encode_to_vec().into(),
            Bytes::new(),
        );

        let response = advance_until_response(&mut cluster);
        match response.msg {
            Some(multi_decryptor_response::Msg::CommitteeSelector(cs_resp)) => match cs_resp.msg {
                Some(committee_selector_response::Msg::CreateCommittee(_)) => {}
                _ => panic!("Expected CreateCommitteeResponse, got {:?}", cs_resp),
            },
            _ => panic!("Expected CommitteeSelector response, got {:?}", response),
        }

        // 1b. Check committee status through MultiDecryptorActor.
        let cs_status_request = CommitteeSelectorRequest {
            msg: Some(committee_selector_request::Msg::CheckCommitteeStatus(
                CheckCommitteeStatusRequest { committee_id: 123 },
            )),
        };
        let multi_decryptor_request_cs_status = MultiDecryptorRequest {
            msg: Some(multi_decryptor_request::Msg::CommitteeSelector(cs_status_request)),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            4,
            multi_decryptor_request_cs_status.encode_to_vec().into(),
            Bytes::new(),
        );

        let response = advance_until_response(&mut cluster);
        match response.msg {
            Some(multi_decryptor_response::Msg::CommitteeSelector(cs_resp)) => match cs_resp.msg {
                Some(committee_selector_response::Msg::CommitteeStatus(status)) => {
                    assert_eq!(status.committee_id, 123);
                    assert_eq!(
                        status.status,
                        committee_status_response::SampleCommitteeStatus::Pending as i32
                    );
                }
                _ => panic!("Expected CommitteeStatusResponse, got {:?}", cs_resp),
            },
            _ => panic!("Expected CommitteeSelector response, got {:?}", response),
        }

        // 2. Test Reputable Decryptor Request (error path: missing
        //    aggregation_config).
        let rd_request_err = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest { aggregation_config: None },
            )),
        };
        let multi_decryptor_request_rd_err = MultiDecryptorRequest {
            msg: Some(multi_decryptor_request::Msg::ReputableDecryptor(rd_request_err)),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            2,
            multi_decryptor_request_rd_err.encode_to_vec().into(),
            Bytes::new(),
        );

        let response = advance_until_response(&mut cluster);
        match response.msg {
            Some(multi_decryptor_response::Msg::ReputableDecryptor(rd_resp)) => match rd_resp.msg {
                Some(reputable_decryptor_response::Msg::Error(status)) => {
                    assert_eq!(status.code, 3); // InvalidArgument
                    assert!(status.message.contains("missing aggregation_config"));
                }
                _ => panic!("Expected Error response, got {:?}", rd_resp),
            },
            _ => panic!("Expected ReputableDecryptor response, got {:?}", response),
        }

        // 3. Test valid Reputable Decryptor CreateSetupContribution using
        //    AggregationConfigProto.
        let rd_request_ok = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest {
                    aggregation_config: Some(AggregationConfigProto {
                        key_id: vec![0xca, 0xfe, 0xba, 0xbe],
                        max_number_of_decryptors: 1,
                        max_number_of_clients: 10,
                        ..Default::default()
                    }),
                },
            )),
        };
        let multi_decryptor_request_rd_ok = MultiDecryptorRequest {
            msg: Some(multi_decryptor_request::Msg::ReputableDecryptor(rd_request_ok)),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            3,
            multi_decryptor_request_rd_ok.encode_to_vec().into(),
            Bytes::new(),
        );

        let response = advance_until_response(&mut cluster);
        match response.msg {
            Some(multi_decryptor_response::Msg::ReputableDecryptor(rd_resp)) => match rd_resp.msg {
                Some(reputable_decryptor_response::Msg::CreateSetupContribution(contrib)) => {
                    let key_contrib = contrib.key_contribution.as_ref().unwrap();
                    assert!(key_contrib.public_key_share.is_some());
                    assert!(key_contrib.proof.is_some());
                }
                _ => panic!("Expected CreateSetupContribution response, got {:?}", rd_resp),
            },
            _ => panic!("Expected ReputableDecryptor response, got {:?}", response),
        }
    }
}
