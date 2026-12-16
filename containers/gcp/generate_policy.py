"""Generates an attestation policy textproto from a server image registry.

Filters registry entries by model and attestation flavor, then writes a policy
file with the matching digests. Every matching entry in the registry is
included: expiry of old server images is handled when the registry is updated
(see update_server_registry.py), not here. If no entry matches, the script fails
instead of writing a policy without an expected image digest, which the client
would reject.

This script must be a pure function of its inputs (the registry file and the
command-line flags). In particular it must not consult the wall clock: it runs
as a cached Bazel action on several builders, and any non-hermetic input makes
the resulting client bundle non-reproducible.

Usage:
    bazelisk run //:generate_policy -- \
        --registry=server_image_registry.json \
        --output=policy.textproto \
        --verifier_type=ITA \
        --model=gemma4_e4b \
        --attestation=ita_alts \
        --max_sw_tcb_age_days=720 \
        --max_hw_tcb_age_days=540

This script is invoked as part of the bazel build in the directory, and its
output incorporated into the other bazel targets in this directory.
"""

import argparse
import json
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate attestation policy from server image registry.")
    parser.add_argument("--registry", required=True,
                        help="Path to server_image_registry.json.")
    parser.add_argument("--output", required=True,
                        help="Output policy textproto path.")
    parser.add_argument("--verifier_type", required=True,
                        choices=["ITA", "GCA"],
                        help="Attestation verifier type.")
    parser.add_argument("--model", default="",
                        help="Filter by model name (empty = all).")
    parser.add_argument("--attestation", default="",
                        help="Filter by attestation flavor (empty = all).")
    parser.add_argument("--min_sw_tcb_date", default="",
                        help="Minimum software TCB date.")
    parser.add_argument("--min_hw_tcb_date", default="",
                        help="Minimum hardware TCB date.")
    parser.add_argument("--max_sw_tcb_age_days", type=int, required=True,
                        help="Maximum software TCB age in days.")
    parser.add_argument("--max_hw_tcb_age_days", type=int, required=True,
                        help="Maximum hardware TCB age in days.")
    parser.add_argument("--min_swversion", default="",
                        help="Minimum Confidential Space image version.")
    args = parser.parse_args(argv)

    with open(args.registry) as f:
        registry = json.load(f)

    digests = []

    for entry in registry.get("images", []):
        if args.model and entry.get("model") != args.model:
            continue
        if args.attestation and entry.get("attestation") != args.attestation:
            continue
        digests.append(entry["digest"])

    # A policy without an expected image digest wouldn't pin the server image,
    # so fail the build rather than write one.
    if not digests:
        sys.exit(
            f"ERROR: No server image in {args.registry} matches "
            f"model='{args.model}' and attestation='{args.attestation}'. "
            "Refusing to generate a policy without an expected image digest.")

    with open(args.output, "w") as f:
        f.write(f"verifier_type: {args.verifier_type}\n")
        f.write("allow_debug: false\n")
        f.write("skip_secboot: false\n")
        f.write(f"max_sw_tcb_age_days: {args.max_sw_tcb_age_days}\n")
        f.write(f"max_hw_tcb_age_days: {args.max_hw_tcb_age_days}\n")
        f.write(f'min_sw_tcb_date: "{args.min_sw_tcb_date}"\n')
        f.write(f'min_hw_tcb_date: "{args.min_hw_tcb_date}"\n')
        f.write('expected_project_id: ""\n')
        f.write('expected_service_account: ""\n')
        f.write(f'min_swversion: "{args.min_swversion}"\n')
        for d in digests:
            f.write(f'expected_image_digest: "{d}"\n')

    print(f"Policy ({args.verifier_type}): {len(digests)} digest(s)",
          file=sys.stderr)
    for i, d in enumerate(digests):
        print(f"  [{i+1}] {d}", file=sys.stderr)


if __name__ == "__main__":
    main()
