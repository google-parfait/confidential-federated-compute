# gVisor container (experimental)

> [!WARNING]
> This container is experimental. It's a prototype for discussion and demos,
> not ready for production use. See [Status and limitations](#status-and-limitations).

An Oak Containers application that runs untrusted, closed-source code once per
privacy unit, each time in a fresh [gVisor](https://gvisor.dev) sandbox. The
code can be any Linux root filesystem, for example a Python application with
native dependencies. This container, the enforcer, is open source and can be
attested. The customer code it runs doesn't need to be.

## How it works

1. **Setup.** The customer's root filesystem arrives as a tar in the
   `rootfs_layer` configuration blob (`WriteConfiguration`). The container
   unpacks it once with `bsdtar`. It then writes the sandbox's OCI config
   itself, so the customer only supplies files. The sandbox runs
   `/entrypoint` from that filesystem, which can be any executable, or a
   symlink to one. It gets:
   - a read-only root;
   - a tmpfs `/tmp`;
   - no network.
2. **Per privacy unit.** Each input is one whole privacy unit, a user session
   as ConstructUserSession emits it: a Federated Compute checkpoint with all
   the unit's records in its string tensor `data`, and the unit's
   `PrivacyIdMetadata` in its protected metadata. `DoFn::Do` fails any input
   without that metadata, so no sandbox sees more than one privacy unit. It
   runs the program once per input with `runsc run`, in a fresh sandbox, on the
   systrap platform because a confidential VM has no KVM. The program reads the
   records as a serialized `GvisorUnitInput` from stdin.
3. **Output.** The program writes its outputs, any number of them, as a
   serialized `GvisorUnitOutput` to stdout. Each input produces one
   checkpoint, whose string tensor `data` holds those outputs. If the program
   fails, times out, exceeds a limit, or writes anything else, the checkpoint
   holds no outputs, and the container counts the unit as `gvisor-unit-failed`
   instead of `gvisor-unit-ok`. The output is encrypted with the first
   reencryption key, so only the pipeline's next node can read it.

`GvisorUnitInput` and `GvisorUnitOutput` are in
[`gvisor_config.proto`](https://github.com/google-parfait/federated-compute/blob/main/fcp/protos/confidentialcompute/gvisor_config.proto):
for each record or output, the byte `0x0A`, the length as a varint, then the
bytes.

The container never parses the records or the outputs themselves. What the
bytes mean is up to the customer's program and the stages around this one. For
example, FedSQL can read the output as a table with a single `data` column.

## Configuration

The container's configuration is an optional
`GvisorContainerInitializeConfiguration`, which sets the limits on each run. The
container uses a default for any limit that it leaves unset:

- `unit_timeout_seconds`: how long the program may run on one privacy unit.
  Default: 600.
- `max_output_bytes`: the bytes the program may write to stdout. Default:
  16 MiB.
- `max_outputs`: the outputs the program may emit. Default: 10,000.
- `max_input_bytes`: the size of a privacy unit's `GvisorUnitInput`. The
  container doesn't run the program on a larger unit. Default: no limit other
  than protobuf's 2 GiB maximum message size.

## Privileges

Oak runs app containers with rootless runc as an unprivileged user. Each
container lives in a user namespace that maps a single uid.

runsc needs two capabilities on top of Oak's defaults (`CAP_AUDIT_WRITE`,
`CAP_KILL`, `CAP_NET_BIND_SERVICE`):

- **`CAP_SYS_ADMIN`:** to create the sandbox's namespaces and its minimal
  chroot.
- **`CAP_SETFCAP`:** to map uid 0 into the nested user namespace it creates.
  Linux 5.12 and later require this.

How they're scoped:

- Both are held only in the container's user namespace.
- [`BUILD`](BUILD) adds them with `oci_runtime_bundle`'s `config_patch`.
- The customer code runs on gVisor's kernel. gVisor's sandbox process drops
  both capabilities before the customer code starts.
- Unpacking the layer needs neither capability. `bsdtar` keeps directories
  writable until it has extracted their contents.

## Building and testing

```sh
cd containers/gvisor
bazelisk build -c opt //:oci_runtime_bundle
bazelisk test //:gvisor_do_fn_test //:process_runner_test
```

The container has its own Bazel module. It pins the gVisor release in
[`MODULE.bazel`](MODULE.bazel).

## Status and limitations

- **Fixed entrypoint.** The sandbox always runs `/entrypoint`. Like the
  tensor names, the entrypoint should come from a configuration.
- **Fixed tensor name.** Records come in and go out in the `data` tensor, as
  in other containers such as sentence_transformers. The input and output
  tensor names should come from the configuration.
- **Failures show only as counters.** The container counts each privacy unit's
  run as `gvisor-unit-ok` or `gvisor-unit-failed`. The host sees the counters
  after every write, so it learns whether each unit's run failed, like it sees
  the size and timing of each output. Why a run failed stays in the sandbox,
  with the program's stderr: debug programs locally, or with test data in a
  test pipeline.
- **Cold start per privacy unit.** Every privacy unit starts a cold sandbox,
  which took 0.3–0.4 s in our tests, plus the program's own startup.
  - gVisor's checkpoint/restore could reuse a snapshot taken before any input
    arrives. That measured about 0.13 s locally, but it isn't wired in.
  - It requires non-rootless runsc.
  - In-process random number generators would have to be reseeded for every
    privacy unit.
- **Limits.** There's no memory limit per privacy unit.
- **Deprecated bundle rule.** The container uses Oak's deprecated
  `oci_runtime_bundle` rule, because its replacement, `app_bundle`, can't add
  capabilities yet.
