# Installation

Install vLLM-GR from a source checkout. Choose the guide for the accelerator
and vendor runtime you will use.

## Supported hardware

| Device | Guide |
| --- | --- |
| CUDA (NVIDIA GPU) | [CUDA installation](installation/gpu.md) |
| AMD Instinct and Radeon GPU (ROCm) | [ROCm installation](installation/rocm.md) |
| Ascend NPU | [Ascend NPU installation](installation/npu.md) |
| MLU | [MLU runtime](#mlu-runtime) |

## Runtime compatibility

The built-in CUDA, ROCm and Ascend platforms require **vLLM 0.36.0**. The
runtime check compares the public package version and accepts a local build
suffix. The CUDA install resolves the pinned vLLM package. The Ascend install
uses the native GR platform plugin and an empty-device vLLM build.

The candidate targets CUDA 13 and native Ascend 910B. The ROCm guide
separates prior hardware results from candidate installation steps.

| Additional Ascend NPU runtime | Supported version |
| --- | --- |
| CANN | `9.3.0` |
| `torch-npu` | `2.14.0` |
| `triton-ascend` | `3.6.0.post2` |

The executable pins live in [platform compatibility checks](../../vllm_gr/platforms/compat.py)
and the [CUDA requirements](../../requirements/cuda.txt). See the
[Ascend runtime requirements](installation/npu.md#native-runtime) for the native stack.

### MLU runtime

Install GR into a prepared Cambricon environment. The MLU target uses the
following paired runtime versions and leaves their installation to that
environment.

| Runtime component | Version |
| --- | --- |
| vLLM | `0.34.0+mlu0.18.1.pt214` |
| vLLM-MLU | `0.18.1+vllm0.34.0.pt214` |
| PyTorch | `2.14.0+cpu` |
| Torch-MLU | `1.35.1+torch2.14.0` |
| Torch-MLU Ops | `1.15.1+torch2.14.0` |
| Triton | `3.4.0+mlu2.1.4` |

The Cambricon vLLM build and its companion vLLM-MLU distribution are separate
packages. Provision both before installing vLLM-GR. The executable pins live
in the [MLU environment check](../../vllm_gr/platforms/mlu/environment.py).

Single-device Beam runs without a KV transfer connector. Use a vendor build
that skips the optional Mooncake adapter when Mooncake is absent. Builds that
import the adapter unconditionally can fail before model load.

From a checkout of vLLM-GR, install against the prepared environment and
check that the native MLU platform resolves to the GR integration.

```bash
VLLM_GR_TARGET_DEVICE=mlu python -m pip install .
python -I - <<'PY_MLU'
from vllm_gr.platforms import get_current_gr_platform

platform = get_current_gr_platform()
if platform.backend_id != "mlu":
    raise RuntimeError(f"Expected the MLU platform, found {platform.backend_id}")
for name, version in platform.check_cli_environment().items():
    print(f"{name}: {version}")
PY_MLU
```

#### Updating the MLU runtime pin

Qualify the Cambricon runtime separately from the CUDA and Ascend pins. The
hosted CUDA and Ascend Buildkite jobs do not validate the Cambricon runtime.
For changes to shared EngineCore or Scheduler compatibility, also run the
[MLU checks](../contributing/ci/local_runner.md#cambricon-mlu-checks) on the
pinned build. The MLU integration maintainers own this device validation until
a dedicated runner is available.

When changing the pin, record the exact vendor pair and the checks that cover
it. Verify model startup, prompt transport, Beam with cold and cached prompts,
waiting requests, and pause and resume. Remove a compatibility branch only
when supported runtimes use the same native contract and the regression runs
pass without the branch.

## Shared steps

All platform guides assume a checkout of this repository:

```bash
git clone https://github.com/vllm-project/vllm-gr.git
cd vllm-gr
```

When installing, set `VLLM_GR_TARGET_DEVICE` to `cuda` for CUDA or ROCm,
`npu` for Ascend, or `mlu` for MLU.
[ROCm vLLM-GR installation](installation/rocm.md#install-vllm-gr)
requires extra `--no-deps` and `--no-build-isolation` arguments so the
CUDA dependency file does not replace the [ROCm vLLM build](installation/rocm.md#install-vllm-from-source).
CPU-only packaging sets `VLLM_GR_TARGET_DEVICE` to `cpu` and provides
packaging and host checks rather than a production
inference backend. When the variable is unset, `setup.py` tries to detect the
Torch backend. An isolated build may have no Torch installation, in which case
the build defaults to CUDA.

After installing in the target environment, check the active interpreter and
the installed distribution metadata. A missing distribution raises
`PackageNotFoundError`.

```bash
python --version
python -c 'from importlib.metadata import version; print(version("vllm-gr"))'
```

Dependency and Python constraints belong to `pyproject.toml`, `setup.py`,
`requirements/`, and `vllm_gr/platforms/compat.py`. See the
[dependency and version policy](../contributing/dependency_policy.md) for
release tags, overrides, and package versions.

## Next

After verifying a non-MLU runtime with [check-env](../cli/check_env.md), use
the [quickstart](quickstart.md) for your first offline request.

The generic OneRec Quickstart does not apply to MLU: it uses width 128 without
a Catalog. The [MLU Beam profile](../design/module/platform_backend.md#mlu-beam-profile)
requires a single-Trie platform constraint table, fixed beam and candidate
widths of four, three generation stages and eager BF16. Start with the
[MLU Beam integration test](../contributing/ci/local_runner.md#cambricon-mlu-checks)
for a working width-four Catalog request.
