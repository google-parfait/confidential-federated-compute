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
extern crate willow_reputable_decryptor_service;

mod test {
    use prost::Message;
    use prost::bytes::Bytes;
    use tcp_integration::harness::*;
    use tcp_proto::runtime::endpoint::out_message;
    use willow_reputable_decryptor_service::actor::ReputableDecryptorActor;
    use willow_reputable_decryptor_service::apps::willow::reputable_decryptor::service::ReputableDecryptorConfig;
    use willow_reputable_decryptor_service::secure_aggregation::willow::{
        AggregationConfigProto, CreateSetupContributionRequest, KeyContribution,
        PartialDecryptionRequest, ReputableDecryptorRequest, ReputableDecryptorResponse,
        ShellAhePartialDecCiphertext as ProstShellAhePartialDecCiphertext,
        VerifyKeyContributionsRequest, reputable_decryptor_request, reputable_decryptor_response,
    };

    // Cryptographic top level test imports
    use ahe_traits::AheBase;
    use prng_traits::SecurePrng;
    use proto_serialization_traits::{FromProto, ToProto};
    use shell_parameters::create_shell_ahe_config;
    use shell_vahe::ShellVahe;
    use vahe_traits::VerifiableEncrypt;
    use willow_reputable_decryptor_service::decryptor::{convert_from_prost, convert_to_prost};

    const DEFAULT_MAX_NUMBER_OF_KEYS: usize = 100;

    fn make_aggregation_config(key_id: &[u8]) -> AggregationConfigProto {
        AggregationConfigProto {
            key_id: key_id.to_vec(),
            max_number_of_decryptors: 1,
            max_decryptor_dropouts: 0,
            max_number_of_clients: 10,
            ..Default::default()
        }
    }

    fn advance_until_response(
        cluster: &mut FakeCluster<ReputableDecryptorActor>,
    ) -> ReputableDecryptorResponse {
        let mut reputable_decryptor_response: Option<ReputableDecryptorResponse> = None;
        let response_messages =
            cluster.advance_until(&mut |envelope_out| match &envelope_out.msg {
                Some(out_message::Msg::DeliverAppMessage(message)) => {
                    let response =
                        ReputableDecryptorResponse::decode(message.message_header.as_ref())
                            .unwrap();
                    reputable_decryptor_response = Some(response);
                    true
                }
                _ => false,
            });

        assert!(!response_messages.is_empty());
        reputable_decryptor_response.unwrap()
    }

    fn new_test_cluster(max_keys: usize) -> FakeCluster<ReputableDecryptorActor> {
        let config = ReputableDecryptorConfig {
            max_number_of_decryptors: 0,
            max_number_of_keys: max_keys as i32,
        };
        let mut config_bytes = Vec::new();
        config.encode(&mut config_bytes).unwrap();
        FakeCluster::new(config_bytes.into())
    }

    #[test]
    fn test_key_setup_and_aggregation_lifecycle() {
        let mut cluster = new_test_cluster(DEFAULT_MAX_NUMBER_OF_KEYS);
        cluster.start_node(1, true, ReputableDecryptorActor::new());
        cluster.advance_until_elected_leader(None);
        assert_eq!(cluster.leader_id(), 1);

        // Use raw non-UTF-8 key_id bytes (matching hex-decoded Keys.KeyId).
        let agg_config = make_aggregation_config(&[0xde, 0xad, 0xbe, 0xef, 0xff]);

        // 1. Create setup contribution.
        let setup_req = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest { aggregation_config: Some(agg_config.clone()) },
            )),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            1,
            setup_req.encode_to_vec().into(),
            Bytes::new(),
        );

        let response = advance_until_response(&mut cluster);
        let c1 = match response.msg {
            Some(reputable_decryptor_response::Msg::CreateSetupContribution(setup_contrib)) => {
                let key_contrib = setup_contrib.key_contribution.as_ref().unwrap();
                assert!(key_contrib.public_key_share.is_some());
                assert!(key_contrib.proof.is_some());
                setup_contrib
            }
            _ => panic!("Expected CreateSetupContribution response, got {:?}", response),
        };

        // 2. Request the same key again, verify setup contribution is
        //    idempotent and identical.
        cluster.send_app_message(
            cluster.leader_id(),
            2,
            setup_req.encode_to_vec().into(),
            Bytes::new(),
        );
        let response2 = advance_until_response(&mut cluster);
        let c2 = match response2.msg {
            Some(reputable_decryptor_response::Msg::CreateSetupContribution(setup_contrib)) => {
                setup_contrib
            }
            _ => panic!("Expected CreateSetupContribution response"),
        };

        assert_eq!(
            c1.key_contribution.as_ref().unwrap().public_key_share.as_ref().unwrap().poly,
            c2.key_contribution.as_ref().unwrap().public_key_share.as_ref().unwrap().poly,
            "Setup contribution must be idempotent and return identical public key share"
        );

        // 3. Verify and aggregate public key contribution.
        let key_contrib = c1.key_contribution.as_ref().unwrap();
        let kc1 = KeyContribution {
            public_key_share: key_contrib.public_key_share.clone(),
            proof: key_contrib.proof.clone(),
        };

        let verify_req = VerifyKeyContributionsRequest {
            key_contributions: vec![kc1],
            aggregation_config: Some(agg_config),
        };

        let aggregate_request = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::VerifyAndAggregateKeyContributions(
                verify_req,
            )),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            3,
            aggregate_request.encode_to_vec().into(),
            Bytes::new(),
        );
        let response3 = advance_until_response(&mut cluster);
        match response3.msg {
            Some(reputable_decryptor_response::Msg::VerifyAndAggregateKeyContributions(
                public_key,
            )) => {
                assert!(public_key.poly.is_some());
            }
            _ => {
                panic!("Expected VerifyAndAggregateKeyContributions response, got {:?}", response3)
            }
        }
    }

    #[test]
    fn test_decryption_and_cache_cleanup_lifecycle() {
        // Test with empty config (0 bytes) to confirm default capacity works.
        let mut cluster = new_test_cluster(0);
        cluster.start_node(1, true, ReputableDecryptorActor::new());
        cluster.advance_until_elected_leader(None);
        assert_eq!(cluster.leader_id(), 1);

        let key_id = vec![0x01, 0xfe, 0x80, 0x7f, 0xab, 0xcd];
        let agg_config = make_aggregation_config(&key_id);

        // 1. Create setup contribution for key_id.
        let setup_req_1 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest { aggregation_config: Some(agg_config.clone()) },
            )),
        };
        cluster.send_app_message(
            cluster.leader_id(),
            1,
            setup_req_1.encode_to_vec().into(),
            Bytes::new(),
        );

        let resp1 = advance_until_response(&mut cluster);
        let setup_contrib = match resp1.msg {
            Some(reputable_decryptor_response::Msg::CreateSetupContribution(contrib)) => contrib,
            _ => panic!("Expected CreateSetupContribution response"),
        };
        let pk_1 = setup_contrib
            .key_contribution
            .as_ref()
            .unwrap()
            .public_key_share
            .as_ref()
            .unwrap()
            .clone();

        // 1b. Create setup contribution for a second distinct key to verify
        //     that max_number_of_keys == 0 preserves the default capacity (100)
        //     and does not evict key 1 when a second key is inserted.
        let key_id_2 = vec![0xaa, 0xbb, 0xcc, 0xdd];
        let agg_config_2 = make_aggregation_config(&key_id_2);
        let setup_req_second_key = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest { aggregation_config: Some(agg_config_2) },
            )),
        };
        cluster.send_app_message(
            cluster.leader_id(),
            10,
            setup_req_second_key.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp_second_key = advance_until_response(&mut cluster);
        match resp_second_key.msg {
            Some(reputable_decryptor_response::Msg::CreateSetupContribution(_)) => {}
            _ => panic!("Expected CreateSetupContribution response, got {:?}", resp_second_key),
        }

        // 2. Aggregate public key contribution for key 1 (single-party setup);
        //    succeeds only if key 1 was not evicted by key 2.
        let key_contrib = setup_contrib.key_contribution.as_ref().unwrap();
        let kc1 = KeyContribution {
            public_key_share: key_contrib.public_key_share.clone(),
            proof: key_contrib.proof.clone(),
        };

        let verify_req = VerifyKeyContributionsRequest {
            key_contributions: vec![kc1],
            aggregation_config: Some(agg_config.clone()),
        };

        let aggregate_request = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::VerifyAndAggregateKeyContributions(
                verify_req,
            )),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            2,
            aggregate_request.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp2 = advance_until_response(&mut cluster);
        let agg_pk_prost = match resp2.msg {
            Some(reputable_decryptor_response::Msg::VerifyAndAggregateKeyContributions(pk)) => pk,
            _ => panic!("Expected VerifyAndAggregateKeyContributions response"),
        };

        // 3. Locally encrypt plaintext using key_id as the ShellVahe context
        //    (NOT a hardcoded string).
        let vahe = ShellVahe::new(create_shell_ahe_config(1).unwrap(), &key_id).unwrap();
        let agg_pk_pb: shell_ciphertexts_rust_proto::ShellAhePublicKey =
            convert_from_prost(&agg_pk_prost).unwrap();
        let agg_pk = <ShellVahe as AheBase>::PublicKey::from_proto(agg_pk_pb, &vahe).unwrap();

        let plaintext: Vec<i64> = vec![0; 8];
        let mut prng = <ShellVahe as AheBase>::Rng::create(
            &<ShellVahe as AheBase>::Rng::generate_seed().unwrap(),
        )
        .unwrap();
        let (ciphertext, _) =
            vahe.verifiable_encrypt(&plaintext, &agg_pk, b"test_nonce", &mut prng).unwrap();

        let pd_ciphertext_pb = vahe.get_partial_dec_ciphertext(&ciphertext).unwrap();
        let pd_ciphertext_pb_proto = pd_ciphertext_pb.to_proto(&vahe).unwrap();
        let pd_ciphertext_prost: ProstShellAhePartialDecCiphertext =
            convert_to_prost(&pd_ciphertext_pb_proto).unwrap();

        // 4. Perform successful partial decryption.
        let dec_request = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::HandlePartialDecryptionRequest(
                PartialDecryptionRequest {
                    partial_dec_ciphertext: Some(pd_ciphertext_prost),
                    aggregation_config: Some(agg_config),
                },
            )),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            3,
            dec_request.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp = advance_until_response(&mut cluster);
        match resp.msg {
            Some(reputable_decryptor_response::Msg::HandlePartialDecryptionRequest(
                partial_dec,
            )) => {
                assert!(partial_dec.partial_decryption.is_some());
            }
            _ => panic!("Expected HandlePartialDecryptionRequest response, got {:?}", resp),
        }

        // 5. Request setup contribution again. Assert that a new public key is
        //    returned because the old key was evicted after being used for
        //    decryption.
        cluster.send_app_message(
            cluster.leader_id(),
            4,
            setup_req_1.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp_new = advance_until_response(&mut cluster);
        let pk_3 = match resp_new.msg {
            Some(reputable_decryptor_response::Msg::CreateSetupContribution(contrib)) => {
                contrib.key_contribution.unwrap().public_key_share.unwrap()
            }
            _ => panic!("Expected CreateSetupContribution response"),
        };

        assert_ne!(
            pk_1.poly, pk_3.poly,
            "Decrypted key setup contribution was served from cache! Cache leak detected."
        );
    }

    #[test]
    fn test_eviction_lifecycle() {
        let mut cluster = new_test_cluster(1);
        cluster.start_node(1, true, ReputableDecryptorActor::new());
        cluster.advance_until_elected_leader(None);

        let cfg_1 = make_aggregation_config(b"key_1");
        let cfg_2 = make_aggregation_config(b"key_2");

        // 1. Create setup contribution for key_1.
        let setup_req_1 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest { aggregation_config: Some(cfg_1.clone()) },
            )),
        };
        cluster.send_app_message(
            cluster.leader_id(),
            1,
            setup_req_1.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp1 = advance_until_response(&mut cluster);
        let setup_contrib_1 = match resp1.msg {
            Some(reputable_decryptor_response::Msg::CreateSetupContribution(contrib)) => contrib,
            _ => panic!("Expected CreateSetupContribution response"),
        };

        // 2. Create setup contribution for key_2, forcing eviction of key_1
        //    (capacity limit is 1).
        let setup_req_2 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest { aggregation_config: Some(cfg_2.clone()) },
            )),
        };
        cluster.send_app_message(
            cluster.leader_id(),
            2,
            setup_req_2.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp2 = advance_until_response(&mut cluster);
        let setup_contrib_2 = match resp2.msg {
            Some(reputable_decryptor_response::Msg::CreateSetupContribution(contrib)) => contrib,
            _ => panic!("Expected CreateSetupContribution response"),
        };

        // 3. Verify and aggregate key_1 should fail because it was evicted.
        let key_contrib_1 = setup_contrib_1.key_contribution.as_ref().unwrap();
        let kc1 = KeyContribution {
            public_key_share: key_contrib_1.public_key_share.clone(),
            proof: key_contrib_1.proof.clone(),
        };

        let aggregate_request_1 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::VerifyAndAggregateKeyContributions(
                VerifyKeyContributionsRequest {
                    key_contributions: vec![kc1],
                    aggregation_config: Some(cfg_1),
                },
            )),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            3,
            aggregate_request_1.encode_to_vec().into(),
            Bytes::new(),
        );
        let response_fail = advance_until_response(&mut cluster);
        match response_fail.msg {
            Some(reputable_decryptor_response::Msg::Error(status)) => {
                assert_eq!(status.code, 9); // FailedPrecondition
                assert!(status.message.contains("not found"));
            }
            _ => panic!("Expected Error response, got {:?}", response_fail),
        }

        // 4. Verify and aggregate key_2 should succeed.
        let key_contrib_2 = setup_contrib_2.key_contribution.as_ref().unwrap();
        let kc2 = KeyContribution {
            public_key_share: key_contrib_2.public_key_share.clone(),
            proof: key_contrib_2.proof.clone(),
        };

        let aggregate_request_2 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::VerifyAndAggregateKeyContributions(
                VerifyKeyContributionsRequest {
                    key_contributions: vec![kc2],
                    aggregation_config: Some(cfg_2),
                },
            )),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            4,
            aggregate_request_2.encode_to_vec().into(),
            Bytes::new(),
        );
        let response_success = advance_until_response(&mut cluster);
        match response_success.msg {
            Some(reputable_decryptor_response::Msg::VerifyAndAggregateKeyContributions(pk)) => {
                assert!(pk.poly.is_some());
            }
            _ => panic!(
                "Expected VerifyAndAggregateKeyContributions response, got {:?}",
                response_success
            ),
        }
    }

    #[test]
    fn test_invalid_inputs_integration() {
        let mut cluster = new_test_cluster(DEFAULT_MAX_NUMBER_OF_KEYS);
        cluster.start_node(1, true, ReputableDecryptorActor::new());
        cluster.advance_until_elected_leader(None);

        let valid_cfg = make_aggregation_config(b"valid_key");

        // 0. Initialize a valid key first to test subsequent commands.
        let init_req = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest { aggregation_config: Some(valid_cfg.clone()) },
            )),
        };
        cluster.send_app_message(
            cluster.leader_id(),
            1,
            init_req.encode_to_vec().into(),
            Bytes::new(),
        );
        let _resp_init = advance_until_response(&mut cluster);

        // 1. CreateSetupContribution with missing aggregation_config.
        let req_1 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest { aggregation_config: None },
            )),
        };
        cluster.send_app_message(
            cluster.leader_id(),
            2,
            req_1.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp_1 = advance_until_response(&mut cluster);
        match resp_1.msg {
            Some(reputable_decryptor_response::Msg::Error(status)) => {
                assert_eq!(status.code, 3); // InvalidArgument
                assert!(status.message.contains("missing aggregation_config"));
            }
            _ => panic!("Expected Error response, got {:?}", resp_1),
        }

        // 2. CreateSetupContribution with empty key_id.
        let req_2 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest {
                    aggregation_config: Some(make_aggregation_config(b"")),
                },
            )),
        };
        cluster.send_app_message(
            cluster.leader_id(),
            3,
            req_2.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp_2 = advance_until_response(&mut cluster);
        match resp_2.msg {
            Some(reputable_decryptor_response::Msg::Error(status)) => {
                assert_eq!(status.code, 3); // InvalidArgument
                assert!(status.message.contains("missing key_id"));
            }
            _ => panic!("Expected Error response, got {:?}", resp_2),
        }

        // 3. CreateSetupContribution with mismatched config for existing
        //    key_id.
        let mut mismatched_cfg = valid_cfg.clone();
        mismatched_cfg.max_number_of_clients = 999;
        let req_3 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest { aggregation_config: Some(mismatched_cfg) },
            )),
        };
        cluster.send_app_message(
            cluster.leader_id(),
            4,
            req_3.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp_3 = advance_until_response(&mut cluster);
        match resp_3.msg {
            Some(reputable_decryptor_response::Msg::Error(status)) => {
                assert_eq!(status.code, 3); // InvalidArgument
                assert!(status.message.contains("does not match"));
            }
            _ => panic!("Expected Error response, got {:?}", resp_3),
        }

        // 4. HandlePartialDecryptionRequest with missing aggregation_config.
        let req_4 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::HandlePartialDecryptionRequest(
                PartialDecryptionRequest::default(),
            )),
        };
        cluster.send_app_message(
            cluster.leader_id(),
            5,
            req_4.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp_4 = advance_until_response(&mut cluster);
        match resp_4.msg {
            Some(reputable_decryptor_response::Msg::Error(status)) => {
                assert_eq!(status.code, 3); // InvalidArgument
                assert!(status.message.contains("missing aggregation_config"));
            }
            _ => panic!("Expected Error response, got {:?}", resp_4),
        }

        // 5. HandlePartialDecryptionRequest with missing
        //    partial_dec_ciphertext.
        let req_5 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::HandlePartialDecryptionRequest(
                PartialDecryptionRequest {
                    partial_dec_ciphertext: None,
                    aggregation_config: Some(valid_cfg.clone()),
                },
            )),
        };
        cluster.send_app_message(
            cluster.leader_id(),
            6,
            req_5.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp_5 = advance_until_response(&mut cluster);
        match resp_5.msg {
            Some(reputable_decryptor_response::Msg::Error(status)) => {
                assert_eq!(status.code, 3); // InvalidArgument
                assert!(status.message.contains("missing partial_dec_ciphertext"));
            }
            _ => panic!("Expected Error response, got {:?}", resp_5),
        }

        // 6. VerifyAndAggregateKeyContributions with empty key_contributions
        //    list.
        let req_6 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::VerifyAndAggregateKeyContributions(
                VerifyKeyContributionsRequest {
                    key_contributions: vec![],
                    aggregation_config: Some(valid_cfg),
                },
            )),
        };
        cluster.send_app_message(
            cluster.leader_id(),
            7,
            req_6.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp_6 = advance_until_response(&mut cluster);
        match resp_6.msg {
            Some(reputable_decryptor_response::Msg::Error(status)) => {
                assert_eq!(status.code, 3); // InvalidArgument
                assert!(
                    status.message.contains("key_contributions list is empty"),
                    "Actual message: {}",
                    status.message
                );
            }
            _ => panic!("Expected Error response, got {:?}", resp_6),
        }
    }

    #[test]
    fn test_decryption_consumes_key_so_cannot_decrypt_twice() {
        let mut cluster = new_test_cluster(DEFAULT_MAX_NUMBER_OF_KEYS);
        cluster.start_node(1, true, ReputableDecryptorActor::new());
        cluster.advance_until_elected_leader(None);

        let key_id = b"key_1";
        let agg_config = make_aggregation_config(key_id);

        // 1. Create setup contribution for key_1.
        let setup_req = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest { aggregation_config: Some(agg_config.clone()) },
            )),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            1,
            setup_req.encode_to_vec().into(),
            Bytes::new(),
        );

        let response = advance_until_response(&mut cluster);
        let c1 = match response.msg {
            Some(reputable_decryptor_response::Msg::CreateSetupContribution(contrib)) => contrib,
            _ => panic!("Expected CreateSetupContribution response, got {:?}", response),
        };

        // 2. Verify and aggregate public key contribution.
        let key_contrib = c1.key_contribution.as_ref().unwrap();
        let kc1 = KeyContribution {
            public_key_share: key_contrib.public_key_share.clone(),
            proof: key_contrib.proof.clone(),
        };

        let aggregate_request = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::VerifyAndAggregateKeyContributions(
                VerifyKeyContributionsRequest {
                    key_contributions: vec![kc1],
                    aggregation_config: Some(agg_config.clone()),
                },
            )),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            2,
            aggregate_request.encode_to_vec().into(),
            Bytes::new(),
        );
        let response3 = advance_until_response(&mut cluster);
        let agg_pk_prost = match response3.msg {
            Some(reputable_decryptor_response::Msg::VerifyAndAggregateKeyContributions(pk)) => pk,
            _ => {
                panic!("Expected VerifyAndAggregateKeyContributions response, got {:?}", response3)
            }
        };

        // 3. Locally encrypt plaintext under key_1's public key with key_id
        //    context.
        let vahe = ShellVahe::new(create_shell_ahe_config(1).unwrap(), key_id).unwrap();
        let agg_pk_pb: shell_ciphertexts_rust_proto::ShellAhePublicKey =
            convert_from_prost(&agg_pk_prost).unwrap();
        let agg_pk = <ShellVahe as AheBase>::PublicKey::from_proto(agg_pk_pb, &vahe).unwrap();

        let plaintext: Vec<i64> = vec![0; 8];
        let mut prng = <ShellVahe as AheBase>::Rng::create(
            &<ShellVahe as AheBase>::Rng::generate_seed().unwrap(),
        )
        .unwrap();
        let (ciphertext, _) =
            vahe.verifiable_encrypt(&plaintext, &agg_pk, b"test_nonce", &mut prng).unwrap();

        let pd_ciphertext_pb = vahe.get_partial_dec_ciphertext(&ciphertext).unwrap();
        let pd_ciphertext_pb_proto = pd_ciphertext_pb.to_proto(&vahe).unwrap();
        let pd_ciphertext_prost: ProstShellAhePartialDecCiphertext =
            convert_to_prost(&pd_ciphertext_pb_proto).unwrap();

        // 4. Perform successful partial decryption.
        let dec_request = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::HandlePartialDecryptionRequest(
                PartialDecryptionRequest {
                    partial_dec_ciphertext: Some(pd_ciphertext_prost.clone()),
                    aggregation_config: Some(agg_config.clone()),
                },
            )),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            3,
            dec_request.encode_to_vec().into(),
            Bytes::new(),
        );
        let resp = advance_until_response(&mut cluster);
        match resp.msg {
            Some(reputable_decryptor_response::Msg::HandlePartialDecryptionRequest(
                partial_dec,
            )) => {
                assert!(partial_dec.partial_decryption.is_some());
            }
            _ => panic!("Expected HandlePartialDecryptionRequest response, got {:?}", resp),
        }

        // 5. Send second decryption command for the same key, which must now
        //    fail.
        let dec_request_fail = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::HandlePartialDecryptionRequest(
                PartialDecryptionRequest {
                    partial_dec_ciphertext: Some(pd_ciphertext_prost),
                    aggregation_config: Some(agg_config),
                },
            )),
        };

        cluster.send_app_message(
            cluster.leader_id(),
            4,
            dec_request_fail.encode_to_vec().into(),
            Bytes::new(),
        );

        let response_fail = advance_until_response(&mut cluster);
        match response_fail.msg {
            Some(reputable_decryptor_response::Msg::Error(status)) => {
                assert_eq!(status.code, 9); // FailedPrecondition
                assert!(status.message.contains("not found"));
            }
            _ => panic!("Expected Error response, got {:?}", response_fail),
        }
    }

    #[test]
    fn test_concurrent_key_setup_idempotency() {
        let mut cluster = new_test_cluster(DEFAULT_MAX_NUMBER_OF_KEYS);
        cluster.start_node(1, true, ReputableDecryptorActor::new());
        cluster.advance_until_elected_leader(None);

        let setup_req = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest {
                    aggregation_config: Some(make_aggregation_config(b"concurrent_key")),
                },
            )),
        };

        // Send two concurrent requests.
        cluster.send_app_message(
            cluster.leader_id(),
            1,
            setup_req.encode_to_vec().into(),
            Bytes::new(),
        );
        cluster.send_app_message(
            cluster.leader_id(),
            2,
            setup_req.encode_to_vec().into(),
            Bytes::new(),
        );

        let mut resp1: Option<ReputableDecryptorResponse> = None;
        let mut resp2: Option<ReputableDecryptorResponse> = None;

        cluster.advance_until(&mut |envelope_out| match &envelope_out.msg {
            Some(out_message::Msg::DeliverAppMessage(message)) => {
                let response =
                    ReputableDecryptorResponse::decode(message.message_header.as_ref()).unwrap();
                if message.correlation_id == 1 {
                    resp1 = Some(response);
                } else if message.correlation_id == 2 {
                    resp2 = Some(response);
                }
                resp1.is_some() && resp2.is_some()
            }
            _ => false,
        });

        let c1 = match resp1.unwrap().msg {
            Some(reputable_decryptor_response::Msg::CreateSetupContribution(contrib)) => contrib,
            _ => panic!("Expected CreateSetupContribution response"),
        };

        let c2 = match resp2.unwrap().msg {
            Some(reputable_decryptor_response::Msg::CreateSetupContribution(contrib)) => contrib,
            _ => panic!("Expected CreateSetupContribution response"),
        };

        assert_eq!(
            c1.key_contribution.as_ref().unwrap().public_key_share.as_ref().unwrap().poly,
            c2.key_contribution.as_ref().unwrap().public_key_share.as_ref().unwrap().poly,
            "Concurrent setup contributions must return identical public key share"
        );
    }

    #[test]
    fn test_concurrent_key_setup_mismatched_config() {
        // Use a 3-node cluster so Raft proposals do not commit synchronously on
        // the leader, allowing two CreateSetupContribution commands for the
        // same key_id to both propose SetupEvents before either applies.
        let mut cluster = new_test_cluster(DEFAULT_MAX_NUMBER_OF_KEYS);
        cluster.start_node(1, true, ReputableDecryptorActor::new());
        cluster.advance_until_elected_leader(None);
        cluster.start_node(2, false, ReputableDecryptorActor::new());
        cluster.add_node_to_cluster(2);
        cluster.start_node(3, false, ReputableDecryptorActor::new());
        cluster.add_node_to_cluster(3);

        let cfg_1 = make_aggregation_config(b"concurrent_mismatch_key");
        let mut cfg_2 = cfg_1.clone();
        cfg_2.max_number_of_clients = 999;

        let setup_req_1 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest { aggregation_config: Some(cfg_1) },
            )),
        };
        let setup_req_2 = ReputableDecryptorRequest {
            msg: Some(reputable_decryptor_request::Msg::CreateSetupContribution(
                CreateSetupContributionRequest { aggregation_config: Some(cfg_2) },
            )),
        };

        // Send two concurrent requests for the same key_id with different
        // configs before either SetupEvent commits.
        cluster.send_app_message(
            cluster.leader_id(),
            1,
            setup_req_1.encode_to_vec().into(),
            Bytes::new(),
        );
        cluster.send_app_message(
            cluster.leader_id(),
            2,
            setup_req_2.encode_to_vec().into(),
            Bytes::new(),
        );

        let mut resp1: Option<ReputableDecryptorResponse> = None;
        let mut resp2: Option<ReputableDecryptorResponse> = None;

        cluster.advance_until(&mut |envelope_out| match &envelope_out.msg {
            Some(out_message::Msg::DeliverAppMessage(message)) => {
                let response =
                    ReputableDecryptorResponse::decode(message.message_header.as_ref()).unwrap();
                if message.correlation_id == 1 {
                    resp1 = Some(response);
                } else if message.correlation_id == 2 {
                    resp2 = Some(response);
                }
                resp1.is_some() && resp2.is_some()
            }
            _ => false,
        });

        match resp1.unwrap().msg {
            Some(reputable_decryptor_response::Msg::CreateSetupContribution(_)) => {}
            other => panic!("Expected CreateSetupContribution for first request, got {:?}", other),
        }

        match resp2.unwrap().msg {
            Some(reputable_decryptor_response::Msg::Error(status)) => {
                assert_eq!(status.code, 3); // InvalidArgument
                assert!(status.message.contains("does not match stored key_id"));
            }
            other => panic!("Expected InvalidArgument error for second request, got {:?}", other),
        }
    }
}
