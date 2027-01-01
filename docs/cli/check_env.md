# vllm check-env

`vllm check-env --gr` runs the selected GR platform's environment check and
reports the runtime versions and platform. The built-in Ascend integration also
checks the active NPU runtime and required ops-rec operators. The built-in MLU
integration checks the installed Cambricon package versions.

## Usage

```bash
vllm check-env --gr          # Validate the selected platform
vllm check-env --gr --npu    # Require the Ascend NPU platform
```

## What it checks

The command runs the check supplied by the selected GR platform. `--npu`
additionally requires the native Ascend platform, including when an installed
GR plugin handles it. See
[runtime compatibility](../getting_started/installation.md#runtime-compatibility)
for the supported built-in runtime versions.

Select the native Ascend platform with `VLLM_PLUGINS=vllm_gr,vllm_gr_ascend`.
The check verifies the vLLM, Torch, torch-npu and CANN versions, NPU
availability, HCCL support, the active Triton-Ascend backend and all six
required ops-rec operator registrations.
See [Ascend installation](../getting_started/installation/npu.md) for the
Triton-Ascend overlay and the device tests that exercise the operators.

The built-in MLU environment check reads installed package metadata for the
pinned Cambricon packages, including vLLM, vLLM-MLU, PyTorch, Torch-MLU,
Torch-MLU Ops and Triton. Use the [MLU runtime versions](../getting_started/installation.md#mlu-runtime)
to prepare the environment. Run the [MLU device tests](../contributing/ci/local_runner.md#cambricon-mlu-checks)
to verify that the operators load and execute.

## Output and exit status

On success the command prints a header followed by one line per validated
item. A CUDA report has this shape, where `<installed-version>` is the
resolved vLLM version.

```text
vLLM-GR environment check passed
  vllm: <installed-version>
  platform: cuda
```

A version mismatch or a missing or broken Ascend runtime raises an error with
the found and required versions, and the command exits non-zero. `--npu` on a
host whose native platform is not Ascend fails the platform check.

## Scope

The check covers the runtime pair for the selected platform only. Unselected
vendor runtimes are not validated, and the command does not import the serving
command's optional dependencies, such as the gRPC extra.

For the package contract behind these versions, see
[installation](../getting_started/installation.md) and
[dependency policy](../contributing/dependency_policy.md).
