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

extern crate alloc;
extern crate willow_reputable_decryptor_service;

mod test {
    use alloc::vec;
    use willow_reputable_decryptor_service::decryptor::ReputableDecryptorState;
    use willow_reputable_decryptor_service::secure_aggregation::willow::AggregationConfigProto;

    fn test_config(key_id: &[u8]) -> AggregationConfigProto {
        AggregationConfigProto {
            key_id: key_id.to_vec(),
            max_number_of_decryptors: 1,
            max_number_of_clients: 10,
            ..Default::default()
        }
    }

    #[test]
    fn test_state_snapshot_roundtrip() {
        let mut state = ReputableDecryptorState::default();
        let key1 = b"key1".to_vec();
        // Raw non-UTF-8 bytes, matching hex-decoded Keys.KeyId.
        let key2 = vec![0xde, 0xad, 0xbe, 0xef, 0xff];
        let seed1 = vec![1; 32];
        let seed2 = vec![2; 32];
        let cfg1 = test_config(&key1);
        let cfg2 = test_config(&key2);

        let _ = state.get_or_insert_key_state(&key1, seed1.clone(), cfg1.clone());
        let _ = state.get_or_insert_key_state(&key2, seed2.clone(), cfg2.clone());

        let snapshot = state.save_snapshot().unwrap();

        let mut state2 = ReputableDecryptorState::default();
        state2.load_snapshot(snapshot).unwrap();

        assert!(state2.decryptor_states.contains_key(&key1));
        assert!(state2.decryptor_states.contains_key(&key2));

        let key_state1_restored = state2.decryptor_states.get(&key1).unwrap();
        assert_eq!(key_state1_restored.prng_seed, seed1);
        assert_eq!(key_state1_restored.aggregation_config, cfg1);

        let key_state2_restored = state2.decryptor_states.get(&key2).unwrap();
        assert_eq!(key_state2_restored.prng_seed, seed2);
        assert_eq!(key_state2_restored.aggregation_config, cfg2);
    }

    #[test]
    fn test_key_limit_and_fifo_eviction() {
        let mut state =
            ReputableDecryptorState { max_number_of_decryptor_states: 2, ..Default::default() };
        let key1 = b"key1".to_vec();
        let key2 = b"key2".to_vec();
        let key3 = b"key3".to_vec();

        let _ = state.get_or_insert_key_state(&key1, vec![1; 32], test_config(&key1));
        let _ = state.get_or_insert_key_state(&key2, vec![2; 32], test_config(&key2));

        assert!(state.decryptor_states.contains_key(&key1));
        assert!(state.decryptor_states.contains_key(&key2));

        // Setup key3 (causes FIFO eviction of the oldest key "key1").
        let _ = state.get_or_insert_key_state(&key3, vec![3; 32], test_config(&key3));

        assert!(!state.decryptor_states.contains_key(&key1), "key1 should be evicted");
        assert!(state.decryptor_states.contains_key(&key2));
        assert!(state.decryptor_states.contains_key(&key3));
    }

    #[test]
    fn test_load_snapshot_failure_preserves_existing_state() {
        let mut state = ReputableDecryptorState::default();
        let existing_key = b"existing_key".to_vec();
        let _ =
            state.get_or_insert_key_state(&existing_key, vec![1; 32], test_config(&existing_key));

        // Build a snapshot where the first entry is valid and the second is
        // missing aggregation_config.
        let mut bad_snapshot = state.save_snapshot().unwrap();
        let mut invalid_entry = bad_snapshot.key_states[0].clone();
        invalid_entry.key_id = b"bad_key".to_vec().into();
        invalid_entry.aggregation_config = None;
        bad_snapshot.key_states.push(invalid_entry);

        assert!(state.load_snapshot(bad_snapshot).is_err());
        assert_eq!(state.decryptor_states.len(), 1);
        assert!(state.decryptor_states.contains_key(&existing_key));
    }
}
