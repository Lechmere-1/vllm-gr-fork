# Working in vLLM-GR

These instructions apply throughout this checkout. [CLAUDE.md](CLAUDE.md)
imports this file so supported tools share the same project rules.

## Find the relevant guidance

vLLM-GR extends an installed vLLM with generative-recommendation inference.
Treat sibling checkouts as references unless the task explicitly targets them.
Verify the imported runtime before relying on a checkout.

- For setup and PR workflow, read [CONTRIBUTING.md](CONTRIBUTING.md).
- For an author's pre-submission check, use the [GR precheck skill](.agents/skills/vllm-gr-precheck/SKILL.md).
- For PR review or re-review, use the [GR review skill](.agents/skills/vllm-gr-pr-review/SKILL.md).
- Before changing runtime behavior, use [development navigation](docs/contributing/development.md)
  to find the owning code and read the relevant linked contract.
- For configuration implementation changes, use the
  [configuration change skill](.agents/skills/vllm-gr-config-change/SKILL.md).
- For performance tuning, benchmark runs, comparisons or result analysis, use the
  [benchmark skill](.agents/skills/vllm-gr-benchmark/SKILL.md).
- To select or run regression tests or write a PR Test Result, use the
  [GR test skill](.agents/skills/vllm-gr-test/SKILL.md). Check the
  [validation levels](docs/contributing/ci/test_levels.md#validation-levels)
  and the affected tests' fixtures and device requirements before selection.
- For documentation-only changes, use the
  [documentation checks](docs/contributing/pre_commit_setup.md#documentation-checks).
- When changing agent guidance or tool integration, read
  [AI instruction maintenance](docs/contributing/agent_instructions.md).

Read the linked skill directly if the agent does not discover it.

## Environment

Follow the [CUDA](docs/getting_started/installation/gpu.md) or [Ascend](docs/getting_started/installation/npu.md)
installation guide in an environment for the target device. Set
`VLLM_GR_TARGET_DEVICE` explicitly for platform-specific installs or wheels.
The deprecated `[gpu]`/`[npu]` extras do not provision those runtimes.

Dependency and Python constraints belong to `pyproject.toml`, `setup.py`,
and `requirements/`. Built-in runtime version pins live in
`vllm_gr/platforms/compat.py`. Preserve these constraints unless compatibility
is part of the task. The NPU requirements depend on a prepared
Ascend runtime. Confirm the interpreter and import origin before runtime work:

```bash
python --version
python -c 'import vllm_gr; print(vllm_gr.__file__)'
```

## Editing

- Follow `pyproject.toml` and `.pre-commit-config.yaml` for formatting, headers,
  and import restrictions. Do not substitute upstream vLLM's tool settings.
- Write shared documentation in English and use characters accepted by
  `tools/pre_commit/check_english.py`; conversation language is unrestricted.
- Generate `vllm_gr/entrypoints/grpc/generated/` from its proto sources using
  `tools/codegen/generate_grpc_proto.py`. Do not hand-edit it or `vllm_gr/_version.py`.
- When changing runtime patch targets, ownership, activation, or removal, update
  both `docs/design/runtime_patch_inventory.md` and `docs/design/patch_inventory.yaml`, with
  the corresponding contract coverage.
- Keep transient task notes and machine-specific model/data paths out of shared
  instructions. Treat historical measurements as evidence for their recorded
  revision and configuration.

## Validation and reporting

`pre-commit run --all-files` includes the full pytest suite with `--run-slow`.
Use explicit hook IDs for documentation changes. Check the prerequisites for the selected accelerator before running
`tools/run_test.sh`.

Every new or moved pytest case declares exactly one L1-L5 level and at least
one platform marker; `--strict-test-levels` rejects unclassified cases. See
[validation levels](docs/contributing/ci/test_levels.md#validation-levels).

Host-oriented tests can still require Torch and vLLM through
`tests/conftest.py`. A CPU wheel or reference implementation does not establish
a production CPU Beam runtime. Choose regression coverage for the changed
behavior and use device tests when it affects kernels, inference, or graphs.

Report exact checks and outcomes, including failures, skips, and unrun coverage.
For hardware results include the runtime, device, model, runner, graph mode,
and output location. Keep functional, graph replay, accuracy, and performance
claims separate; preserve the accepted benchmark policy and input identity.
