# Ascend NPU installation

The native Ascend backend runs Beam search on one NPU with vLLM ModelRunner
V2. The platform, Worker, attention backend and graph runner ship in the
`vllm-gr` wheel. Use a clean environment with only the platform plugin
provided by this wheel.

## Native runtime

The [A2 image](../../../docker/Dockerfile.npu.ci) targets Linux ARM64.
It builds vLLM 0.36.0 with `VLLM_TARGET_DEVICE=empty` and
uses CANN 9.3.0, Torch 2.14.0, torch-npu 2.14.0 and HCCL.

The tested A2 configuration pairs the CPU build of Torch 2.14.0 with
torch-npu 2.14.0. GR checks both public versions at startup. The minimum
compatible pair for CANN 9.3.0 has not been established. The upstream
vLLM build dependency alone does not establish that minimum for the
empty-device runtime. Native Ascend does not load the vLLM-Ascend provider.

The [runtime constraints](../../../docker/ascend/runtime-constraints.txt)
pin the Python packages. The build installs Triton 3.6.0 followed by
Triton-Ascend 3.6.0.post2 and provides the xLLM CANN operators and
`custom_ops_lib` binding.

Torch 2.14 requires C++20 for extensions that include its headers.
The image applies a [Torch launcher patch](../../../docker/ascend/triton-torch-cxx20.patch)
after installing the pinned Triton-Ascend overlay. Reinstalling the overlay
replaces the patched file. Rebuild the image after changing the overlay.
The native compiler uses JIT for FX fragments. Its live callables cannot be
serialized as whole-model AOT artifacts.

## Build the A2 image

From the repository root, use an ARM64 Docker Buildx builder.

```bash
docker buildx bake -f docker/npu-ci.hcl --load \
  --set npu.tags=vllm-gr:ascend-native npu
```

Run the image on a host with a compatible driver. Expose the assigned NPU
and its driver libraries to the container. The image includes the GR CLI
dispatch patch and installs the checkout in `/opt/vllm-gr`.

## Install in an existing native A2 environment

If the runtime and operators above are already available, install GR from
the repository root. The Python package alone cannot provision CANN,
the host driver or the xLLM operators.

```bash
export VLLM_GR_TARGET_DEVICE=npu
export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
python -m pip install -e . --no-build-isolation -c docker/ascend/runtime-constraints.txt
```

For an existing environment with an unmodified Triton-Ascend 3.6.0.post2
overlay, apply the same patch once before launching a worker. Check the
target environment first and run the cold build test on an assigned NPU.

```bash
overlay=$(python -c 'from importlib.metadata import distribution; d = distribution("triton-ascend"); assert d.version == "3.6.0.post2"; print(d.locate_file(""))')
patch_file="$PWD/docker/ascend/triton-torch-cxx20.patch"
GIT_CEILING_DIRECTORIES="$(dirname "$overlay")" git -C "$overlay" apply "$patch_file"
python -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin --strict-test-levels \
  tests/ascend/test_npu_worker_lifecycle.py::test_triton_torch_launcher_cold_build
```

Use the same plugin selection in every driver and worker process.
`vllm_gr_ascend` is the vLLM platform entry point registered by GR.
If you are upgrading, [check saved configurations and Python calls](../../configuration/README.md#upgrade-saved-configurations-and-python-calls)
before starting the engine.
For `vllm ... --gr`, also enable [CLI dispatch](../../cli/README.md#enable-gr-dispatch).

## Verify the runtime

```bash
export VLLM_GR_TARGET_DEVICE=npu
export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
npu-smi info
python -m vllm_gr.entrypoints.cli.main check-env --gr --npu
```

Expect `platform: ascend` and the native runtime versions. For an
end-to-end check, set `ONEREC_MODEL` to the local OneRec checkpoint and
run the [Ascend quickstart](../quickstart.md#ascend). Use complete Prefill,
128-token KV blocks and a Beam configuration. Ordinary sampling requests
are unsupported. The native backend uses XAttention for Beam Decode.

## Dependency checking on Ascend

The image retains NumPy 2.2.6 for OpenCV. Triton-Ascend 3.6.0.post2
declares a conflicting NumPy 1.26.4 dependency. The image checks this
specific exception and fails on other dependency conflicts. Installing
upstream Triton again can overwrite the Ascend overlay. Verify that
`triton.backends.backends` contains `ascend` after updating the environment.
