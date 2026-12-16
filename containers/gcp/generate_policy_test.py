# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for generate_policy.py."""

import json
import os
import tempfile
import unittest

import generate_policy

REGISTRY = {
    "images": [
        {"model": "gemma4_e4b", "attestation": "ita_alts", "digest": "sha256:aaa"},
        {"model": "gemma4_e4b", "attestation": "gca", "digest": "sha256:bbb"},
        {"model": "gemma4_31b", "attestation": "ita_alts", "digest": "sha256:ccc"},
    ]
}


class GeneratePolicyTest(unittest.TestCase):

    def setUp(self):
        super().setUp()
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.registry_path = os.path.join(tmp_dir.name, "registry.json")
        self.output_path = os.path.join(tmp_dir.name, "policy.textproto")

    def generate(self, registry, *filter_args):
        with open(self.registry_path, "w") as f:
            json.dump(registry, f)
        generate_policy.main([
            f"--registry={self.registry_path}",
            f"--output={self.output_path}",
            "--verifier_type=ITA",
            "--max_sw_tcb_age_days=720",
            "--max_hw_tcb_age_days=540",
            *filter_args,
        ])

    def expected_digests(self):
        with open(self.output_path) as f:
            return [
                line.split('"')[1]
                for line in f
                if line.startswith("expected_image_digest:")
            ]

    def test_includes_every_entry_without_filters(self):
        self.generate(REGISTRY)
        self.assertEqual(
            self.expected_digests(), ["sha256:aaa", "sha256:bbb", "sha256:ccc"])

    def test_includes_only_matching_entries(self):
        self.generate(REGISTRY, "--model=gemma4_e4b", "--attestation=ita_alts")
        self.assertEqual(self.expected_digests(), ["sha256:aaa"])

    def test_fails_if_no_entry_matches(self):
        with self.assertRaises(SystemExit) as cm:
            self.generate(REGISTRY, "--model=gemma4_31b", "--attestation=gca")
        self.assertIn("No server image", str(cm.exception.code))
        self.assertFalse(os.path.exists(self.output_path))

    def test_fails_on_empty_registry(self):
        with self.assertRaises(SystemExit) as cm:
            self.generate({"images": []})
        self.assertIn("No server image", str(cm.exception.code))
        self.assertFalse(os.path.exists(self.output_path))


if __name__ == "__main__":
    unittest.main()
