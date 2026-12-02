// Copyright 2024 The Trusted Computations Platform Authors.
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

use std::io::Result;
use std::path::{Path, PathBuf};

fn main() -> Result<()> {
    let secure_aggregation_proto_file = std::env::var("SECURE_AGGREGATION_PROTO_PATH")
        .expect("SECURE_AGGREGATION_PROTO_PATH must be set");

    let suffix = "willow/proto/willow/committee_selector.proto";
    let secure_aggregation_root = if secure_aggregation_proto_file.ends_with(suffix) {
        &secure_aggregation_proto_file[..secure_aggregation_proto_file.len() - suffix.len()]
    } else {
        panic!(
            "SECURE_AGGREGATION_PROTO_PATH has unexpected format: {}",
            secure_aggregation_proto_file
        );
    };
    let secure_aggregation_dir = Path::new(secure_aggregation_root);

    let protobuf_descriptor_proto_file = std::env::var("PROTOBUF_DESCRIPTOR_PROTO_PATH")
        .expect("PROTOBUF_DESCRIPTOR_PROTO_PATH must be set");
    let descriptor_suffix = "google/protobuf/descriptor.proto";
    let protobuf_root = if protobuf_descriptor_proto_file.ends_with(descriptor_suffix) {
        &protobuf_descriptor_proto_file
            [..protobuf_descriptor_proto_file.len() - descriptor_suffix.len()]
    } else {
        panic!(
            "PROTOBUF_DESCRIPTOR_PROTO_PATH has unexpected format: {}",
            protobuf_descriptor_proto_file
        );
    };
    let protobuf_dir = Path::new(protobuf_root);

    micro_rpc_build::compile(
        &[
            PathBuf::from("proto/willow_committee_selector.proto"),
            secure_aggregation_dir.join(suffix),
        ],
        &[Path::new("proto"), secure_aggregation_dir, protobuf_dir],
        micro_rpc_build::CompileOptions {
            bytes: vec![
                ".apps.willow.committee_selector.service.CommitteeSelectorSnapshot".to_string(),
            ],
            ..Default::default()
        },
    );
    Ok(())
}
