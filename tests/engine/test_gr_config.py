# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""GR settings through CLI, Python and native engine creation."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from tests.helpers.gr_config import (
    OpaqueAdditionalConfig,
    SchedulerConfigStub,
    config_host,
    engine_args_from_file,
    fixed_beam_mapping,
    prepared_engine_args,
    test_platform,
)
from vllm_gr.config import (
    ConstraintMode,
    GRAttentionBackend,
    GRConfig,
    gr_config_from_mapping,
    gr_config_to_mapping,
)
from vllm_gr.config.parser import GR_CONFIG_KEY, parse_gr_config

ATTENTION_BACKEND_KEY = "vllm_gr_attention_backend"

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_engine_config_entrypoint_preserves_unrelated_config(tmp_path: Path) -> None:
    from vllm_gr.engine.arg_utils_gr import create_engine_config

    vllm_config = config_host({"unrelated": True})
    engine_args = engine_args_from_file(
        tmp_path, {"gr": {"beam_width": None, "candidate_width": None}}
    )
    with (
        mock.patch(
            "vllm_gr.engine.arg_utils_gr.origin_create_engine_config",
            return_value=vllm_config,
        ),
        mock.patch(
            "vllm_gr.engine.arg_utils.get_current_gr_platform",
            return_value=test_platform(None),
        ),
    ):
        result = create_engine_config(engine_args)

    assert GRConfig.from_vllm_config(result).beam_max_width is None
    assert result.additional_config["unrelated"] is True


@pytest.mark.parametrize("entrypoint", ["python", "serve"])  # type: ignore[misc]
@pytest.mark.parametrize("source", ["argument", "yaml"])  # type: ignore[misc]
def test_native_model_compilation_option_reaches_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entrypoint: str, source: str
) -> None:
    """Native mode NONE reaches GR engine config via both public entry points."""
    import vllm.config.vllm as native_config
    import vllm.engine.arg_utils as native_arg_utils
    from transformers import Qwen3Config
    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.engine.arg_utils import EngineArgs
    from vllm.platforms.interface import DeviceCapability

    from tests.helpers.native_platform import native_platform
    from vllm_gr import plugin
    from vllm_gr.engine import arg_utils
    from vllm_gr.entrypoints import gr as frontend

    monkeypatch.setattr("vllm.plugins.plugins_loaded", True)
    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    current_platform = native_platform("CUDA", "cuda")
    monkeypatch.setattr(native_config, "current_platform", current_platform)
    monkeypatch.setattr(
        type(current_platform),
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(8, 0)),
    )
    model = tmp_path / "model"
    Qwen3Config(
        vocab_size=1024,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=512,
        max_position_embeddings=4096,
        architectures=["Qwen3ForCausalLM"],
    ).save_pretrained(model)
    path = tmp_path / "engine.yaml"
    path.write_text("compilation-config:\n  mode: NONE\n  backend: inductor\ngr: {}\n")
    compilation = {"mode": "NONE", "backend": "inductor"}

    if entrypoint == "python":
        captured: list[Any] = []

        def native_llm(self: Any, model: str, **kwargs: Any) -> None:
            captured.append(EngineArgs(model=model, **kwargs))
            self.llm_engine = SimpleNamespace(vllm_config=SimpleNamespace(additional_config={}))

        monkeypatch.setattr(frontend.LLM, "__init__", native_llm)
        monkeypatch.setattr(frontend, "_install_renderer_eos_token_id_cache", lambda: None)
        monkeypatch.setattr(plugin, "initialize_runtime", lambda: None)
        options: dict[str, Any] = (
            {"config": path} if source == "yaml" else {"gr": {}, "compilation_config": compilation}
        )
        frontend.GRLLM(model=str(model), **options)
        assert len(captured) == 1
        args = captured[0]
    else:
        argv = ["serve", str(model)]
        if source == "yaml":
            argv += ["--config", str(path)]
        else:
            argv += ["--gr-config", "{}", "--compilation-config", json.dumps(compilation)]
        args = _serve_engine_args(monkeypatch, _parser().parse_args(argv))

    args.skip_tokenizer_init = True
    args.load_format = "dummy"
    args.max_model_len = 1024
    args.max_num_batched_tokens = 1024
    args.max_num_seqs = 8
    args.enable_chunked_prefill = False
    assert args.enforce_eager is False
    with (
        mock.patch.object(native_arg_utils, "current_platform", current_platform),
        mock.patch.object(type(current_platform), "check_and_update_config", return_value=None),
        mock.patch.object(type(current_platform), "support_static_graph_mode", return_value=True),
        mock.patch.object(arg_utils, "get_current_gr_platform", return_value=test_platform("cuda")),
    ):
        config = arg_utils.create_engine_config(args)
    assert config.compilation_config.mode is CompilationMode.NONE
    assert "all" in config.compilation_config.custom_ops
    assert config.compilation_config.ir_enable_torch_wrap is False
    assert config.compilation_config.cudagraph_mode is CUDAGraphMode.FULL_DECODE_ONLY
    assert config.model_config.enforce_eager is False


@pytest.mark.parametrize("entrypoint", ["python", "serve"])  # type: ignore[misc]
@pytest.mark.parametrize("keep_graph_setting", [False, True])  # type: ignore[misc]
def test_native_compilation_explicit_mode_overrides_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entrypoint: str, keep_graph_setting: bool
) -> None:
    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.config.utils import is_runtime_default
    from vllm.engine.arg_utils import EngineArgs

    from vllm_gr import plugin
    from vllm_gr.entrypoints import gr as frontend

    monkeypatch.setattr("vllm.plugins.plugins_loaded", True)
    path = tmp_path / "engine.yaml"
    path.write_text("compilation-config:\n  mode: NONE\n  cudagraph_mode: NONE\ngr: {}\n")
    compilation = {"mode": "VLLM_COMPILE", "backend": "inductor"}
    if keep_graph_setting:
        compilation["cudagraph_mode"] = "NONE"
    if entrypoint == "python":
        captured: list[Any] = []

        def native_llm(self: Any, model: str, **kwargs: Any) -> None:
            captured.append(EngineArgs(model=model, **kwargs))
            self.llm_engine = SimpleNamespace(vllm_config=SimpleNamespace(additional_config={}))

        monkeypatch.setattr(frontend.LLM, "__init__", native_llm)
        monkeypatch.setattr(frontend, "_install_renderer_eos_token_id_cache", lambda: None)
        monkeypatch.setattr(plugin, "initialize_runtime", lambda: None)
        frontend.GRLLM(model=str(tmp_path), config=path, compilation_config=compilation)
        assert len(captured) == 1
        args = captured[0]
    else:
        argv = [
            "serve",
            str(tmp_path),
            "--config",
            str(path),
            "--compilation-config",
            json.dumps(compilation),
        ]
        args = _serve_engine_args(monkeypatch, _parser().parse_args(argv))
    assert args.compilation_config.mode is CompilationMode.VLLM_COMPILE
    if keep_graph_setting:
        assert args.compilation_config.cudagraph_mode is CUDAGraphMode.NONE
    else:
        assert is_runtime_default(args.compilation_config.cudagraph_mode)


def test_native_cli_preserves_upstream_defaults_and_explicit_options() -> None:
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    defaults = parser.parse_args([])
    assert defaults.max_model_len is None
    assert defaults.max_num_batched_tokens is None
    assert defaults.enable_chunked_prefill is None
    assert defaults.enable_prefix_caching is None

    overridden = parser.parse_args(
        [
            "--max-model-len",
            "4096",
            "--max-num-batched-tokens",
            "4096",
            "--enable-chunked-prefill",
            "--enable-prefix-caching",
        ]
    )
    assert overridden.max_model_len == 4096
    assert overridden.max_num_batched_tokens == 4096
    assert overridden.enable_chunked_prefill is True
    assert overridden.enable_prefix_caching is True


def test_engine_config_preserves_opaque_additional_config_without_gr_overrides() -> None:
    from vllm_gr.engine.arg_utils_gr import create_engine_config

    additional_config = OpaqueAdditionalConfig()
    vllm_config = config_host(additional_config)
    engine_args = SimpleNamespace(
        attention_backend=None,
        attention_config=None,
    )
    with mock.patch(
        "vllm_gr.engine.arg_utils_gr.origin_create_engine_config",
        return_value=vllm_config,
    ):
        result = create_engine_config(engine_args)

    assert GRConfig.from_vllm_config(result).beam_max_width is None
    assert result.additional_config is additional_config


def test_engine_config_rejects_invalid_raw_gr_value_without_cli_override() -> None:
    from vllm_gr.engine.arg_utils_gr import create_engine_config

    engine_args = SimpleNamespace(
        attention_backend=None,
        attention_config=None,
    )
    with (
        mock.patch(
            "vllm_gr.engine.arg_utils_gr.origin_create_engine_config",
            return_value=config_host({ATTENTION_BACKEND_KEY: "INVALID"}),
        ),
        pytest.raises(ValueError, match="Removed vLLM-GR configuration keys"),
    ):
        engine_args.additional_config = {ATTENTION_BACKEND_KEY: "INVALID"}
        create_engine_config(engine_args)


def test_worker_attention_selection_propagates_config_validation_errors() -> None:
    """The Worker reads the engine's GR settings when it writes the native
    backend field; an invalid attention backend must surface there too, and
    leave the field untouched."""
    from vllm_gr.platforms import select_gr_attention_backend

    host = config_host({"vllm_gr": {"attention-config": {"backend": "INVALID"}, "gr": {}}})
    host.attention_config = SimpleNamespace(backend=None)
    with pytest.raises(ValueError, match="unsupported.*attention_backend"):
        select_gr_attention_backend(host)
    assert host.attention_config.backend is None


def test_npu_beam_without_catalog_stays_unconstrained(tmp_path: Path) -> None:
    """A catalog-free NPU deployment uses full-vocabulary generation."""
    from vllm_gr.engine.arg_utils_gr import create_engine_config

    vllm_config = config_host(device="npu")
    vllm_config.device_config = SimpleNamespace(device="npu")
    with (
        mock.patch(
            "vllm_gr.engine.arg_utils_gr.origin_create_engine_config",
            return_value=vllm_config,
        ),
        mock.patch(
            "vllm_gr.engine.arg_utils_gr.get_current_gr_platform",
            return_value=test_platform("npu"),
        ),
    ):
        result = create_engine_config(
            engine_args_from_file(
                tmp_path, {"gr": {"beam_width": [128] * 3, "candidate_width": [128] * 3}}
            )
        )

    config = GRConfig.from_vllm_config(result)
    assert config.constraint_config.mode is ConstraintMode.NONE
    assert config.constraint_config.table is None


def test_cuda_beam_enables_worker_decision_by_default(tmp_path: Path) -> None:
    from vllm_gr.engine.arg_utils_gr import create_engine_config

    engine_args = engine_args_from_file(
        tmp_path, {"gr": {"beam_width": [128] * 3, "candidate_width": [128] * 3}}
    )
    with (
        mock.patch(
            "vllm_gr.engine.arg_utils_gr.origin_create_engine_config",
            return_value=config_host(),
        ),
        mock.patch(
            "vllm_gr.engine.arg_utils_gr.get_current_gr_platform",
            return_value=test_platform("cuda"),
        ),
    ):
        result = create_engine_config(engine_args)

    config = GRConfig.from_vllm_config(result)
    assert config.beam_worker_decision is True


def test_ascend_implicit_custom_rejects_native_attention(tmp_path: Path) -> None:
    from vllm_gr.engine import arg_utils

    args = engine_args_from_file(
        tmp_path, {"gr": {"beam_width": [4] * 3, "candidate_width": [4] * 3}}
    )
    args.attention_backend = "FLASH_ATTN"
    args.enforce_eager = True
    with (
        mock.patch.object(arg_utils, "origin_create_engine_config") as create,
        mock.patch.object(arg_utils, "get_current_gr_platform", return_value=test_platform("npu")),
        pytest.raises(ValueError, match="CUSTOM.*FLASH_ATTN"),
    ):
        arg_utils.create_engine_config(args)
    create.assert_not_called()
    assert args.enforce_eager is True


@pytest.mark.parametrize("platform", ["cuda", "npu"])  # type: ignore[misc]
@pytest.mark.parametrize("native_eager", [True, False])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "settings",
    [
        {},
        {"beam_graph_enabled": False},
        {"prefill_graph_enabled": False},
        {"beam_graph_enabled": False, "prefill_graph_enabled": False},
    ],
)
def test_beam_graph_flags_preserve_native_eager(
    tmp_path: Path, platform: str, native_eager: bool, settings: dict[str, bool]
) -> None:
    from vllm_gr.engine import arg_utils

    args = prepared_engine_args(model=str(tmp_path), gr=settings, enforce_eager=native_eager)
    with (
        mock.patch.object(
            arg_utils, "origin_create_engine_config", return_value=config_host(device=platform)
        ) as create,
        mock.patch.object(
            arg_utils, "get_current_gr_platform", return_value=test_platform(platform)
        ),
    ):
        config = parse_gr_config(arg_utils.create_engine_config(args))

    assert args.enforce_eager is native_eager
    assert create.call_args.args[0].enforce_eager is native_eager
    assert config.beam_graph_enabled is settings.get("beam_graph_enabled", True)
    assert config.deployment.prefill_graph_enabled is settings.get("prefill_graph_enabled", True)


@pytest.mark.parametrize("platform", ["cpu", "cuda", "npu", "external"])  # type: ignore[misc]
@pytest.mark.parametrize("worker_decision", [None, False, True])  # type: ignore[misc]
def test_engine_config_preserves_explicit_decision_controls(
    tmp_path: Path,
    platform: str,
    worker_decision: bool | None,
) -> None:
    from vllm_gr.engine.arg_utils_gr import create_engine_config

    initial = GRConfig(
        beam_max_width=32,
        beam_worker_decision=worker_decision,
    )
    vllm_config = config_host(device=platform)
    vllm_config.device_config = SimpleNamespace(device=platform)
    engine_args = engine_args_from_file(tmp_path, gr_config_to_mapping(initial))
    engine_args.enforce_eager = True
    service = test_platform(platform)
    # An external platform can require Beam-only without selecting Ascend policies.
    if platform == "external":
        service.requires_beam_only = True
        service.backend_id = "external"
    with (
        mock.patch(
            "vllm_gr.engine.arg_utils_gr.origin_create_engine_config", return_value=vllm_config
        ) as create,
        mock.patch(
            "vllm_gr.engine.arg_utils_gr.get_current_gr_platform",
            return_value=service,
        ),
    ):
        result = GRConfig.from_vllm_config(create_engine_config(engine_args))
    assert create.call_args.args[0].enforce_eager is True
    assert result.deployment.beam_only is (platform in ("npu", "external"))
    assert (result.attention_backend is GRAttentionBackend.CUSTOM) is (platform == "npu")
    expected_worker = worker_decision
    if platform in ("cuda", "npu") and expected_worker is None:
        expected_worker = True
    assert result.beam_worker_decision is expected_worker


@pytest.mark.parametrize("max_num_seqs", [1, 2, 3])  # type: ignore[misc]
def test_default_capture_sizes_preserve_smaller_engine_capacity(
    monkeypatch: pytest.MonkeyPatch, max_num_seqs: int
) -> None:
    from vllm_gr.engine import arg_utils_gr

    host = SimpleNamespace(
        additional_config={},
        scheduler_config=SchedulerConfigStub(max_num_seqs=max_num_seqs, async_scheduling=True),
    )
    monkeypatch.setattr(arg_utils_gr, "origin_create_engine_config", lambda *args: host)
    monkeypatch.setattr(arg_utils_gr, "get_current_gr_platform", lambda: test_platform(None))
    assert arg_utils_gr.create_engine_config(SimpleNamespace()) is host
    assert host.scheduler_config.max_num_seqs == max_num_seqs
    assert GRConfig.from_vllm_config(host).deployment.beam_batch_sizes == (1, 2, 4)


@pytest.mark.parametrize("max_num_seqs", [4, 7, 8])  # type: ignore[misc]
def test_engine_creation_preserves_beam_batch_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_num_seqs: int
) -> None:
    from vllm_gr.engine import arg_utils_gr

    host = SimpleNamespace(
        additional_config={},
        scheduler_config=SchedulerConfigStub(max_num_seqs=max_num_seqs, async_scheduling=True),
    )
    args = engine_args_from_file(tmp_path, {"gr": {"beam_batch_sizes": [1, 3, 7]}})
    monkeypatch.setattr(arg_utils_gr, "origin_create_engine_config", lambda *args: host)
    monkeypatch.setattr(arg_utils_gr, "get_current_gr_platform", lambda: test_platform(None))
    assert arg_utils_gr.create_engine_config(args) is host
    assert GRConfig.from_vllm_config(host).deployment.beam_batch_sizes == (1, 3, 7)
    GRConfig().write_to_vllm_config(host)
    assert host.scheduler_config.max_num_seqs == max_num_seqs
    assert GRConfig.from_vllm_config(host).deployment.beam_batch_sizes == (1, 2, 4)


@pytest.mark.parametrize("batch_size", [1, 2, 4])  # type: ignore[misc]
def test_engine_creation_preserves_flat_graph_batch_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_size: int
) -> None:
    from vllm_gr.engine import arg_utils_gr

    config = config_host()
    args = engine_args_from_file(tmp_path, {"gr": {"decode_graph_batch_size": batch_size}})
    monkeypatch.setattr(arg_utils_gr, "origin_create_engine_config", lambda *args: config)
    monkeypatch.setattr(arg_utils_gr, "get_current_gr_platform", lambda: test_platform(None))

    assert arg_utils_gr.create_engine_config(args) is config
    assert GRConfig.from_vllm_config(config).beam_graph_batch_size == batch_size


@pytest.mark.parametrize("use_v2", [False, True])  # type: ignore[misc]
def test_canonical_inputs_produce_identical_worker_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_v2: bool
) -> None:
    from vllm_gr.engine import arg_utils_gr

    raw = {
        "gr": {
            "beam_width": [128, 128, 128],
            "candidate_width": [128, 128, 128],
            "max_decode_steps": 3,
            "worker_decision": True,
            "constraint_mode": "none",
            "constraint_table": None,
        }
    }
    original = json.dumps(raw, sort_keys=True)
    monkeypatch.setattr(arg_utils_gr, "get_current_gr_platform", lambda: test_platform("cuda"))
    outputs = []
    for from_file in (False, True):
        host = SimpleNamespace(
            additional_config={"unrelated": 1},
            scheduler_config=SchedulerConfigStub(async_scheduling=True),
            use_v2_model_runner=use_v2,
        )
        monkeypatch.setattr(
            arg_utils_gr, "origin_create_engine_config", mock.Mock(return_value=host)
        )
        args = (
            engine_args_from_file(tmp_path, raw)
            if from_file
            else SimpleNamespace(additional_config={"vllm_gr": raw})
        )
        arg_utils_gr.create_engine_config(args)
        assert host.additional_config["unrelated"] == 1
        assert json.dumps(raw, sort_keys=True) == original
        outputs.append(json.dumps(host.additional_config, sort_keys=True))
        # Workers reconstruct and reserialize the normalized transport snapshot.
        worker = SimpleNamespace(additional_config=json.loads(outputs[-1]))
        config = GRConfig.from_vllm_config(worker)
        assert config.beam_max_width == 128 and config.beam_worker_decision is True
        config.write_to_vllm_config(worker)
        assert json.dumps(worker.additional_config, sort_keys=True) == outputs[-1]
    assert outputs[0] == outputs[1]


def test_engine_creation_writes_enabled_canonical_config(
    tmp_path: Path,
) -> None:
    from vllm_gr.engine.arg_utils_gr import create_engine_config

    vllm_config = config_host()
    engine_args = engine_args_from_file(
        tmp_path, fixed_beam_mapping(str(tmp_path / "table.safetensors"))
    )
    with (
        mock.patch(
            "vllm_gr.engine.arg_utils_gr.origin_create_engine_config",
            return_value=vllm_config,
        ),
        mock.patch(
            "vllm_gr.engine.arg_utils_gr.get_current_gr_platform",
            return_value=test_platform(None),
        ),
    ):
        assert create_engine_config(engine_args) is vllm_config
    assert gr_config_from_mapping(vllm_config.additional_config[GR_CONFIG_KEY]).beam_max_width == 32


@pytest.mark.parametrize("explicit_defaults", [False, True], ids=["sparse", "explicit-defaults"])  # type: ignore[misc]
def test_canonical_input_paths_share_serialization_and_compile_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_defaults: bool
) -> None:
    from vllm.config import SchedulerConfig, VllmConfig
    from vllm.config.kernel import IrOpPriorityConfig

    from vllm_gr.engine import arg_utils_gr

    raw = {
        "gr": {
            "beam_graph_enabled": True,
            "beam_width": [128] * 3,
            "max_decode_steps": 3,
            "worker_decision": True,
            "constraint_mode": "none",
            "constraint_table": None,
            "candidate_width": [128] * 3,
        },
        "attention-config": {"backend": "CUSTOM"},
    }
    expected = gr_config_from_mapping(raw)
    if explicit_defaults:
        raw = gr_config_to_mapping(expected)
    original_raw = deepcopy(raw)
    unrelated = {"enabled": True}

    def host_config() -> VllmConfig:
        return VllmConfig(
            scheduler_config=SchedulerConfig.default_factory(
                max_num_batched_tokens=8192, enable_chunked_prefill=False
            ),
            additional_config={"other_plugin": unrelated},
        )

    offline = host_config()
    online = host_config()
    # Isolate configuration normalization from accelerator startup policy.
    monkeypatch.setattr(arg_utils_gr, "get_current_gr_platform", lambda: test_platform(None))
    for host, engine_args in (
        (offline, engine_args_from_file(tmp_path, raw)),
        (online, engine_args_from_file(tmp_path, gr_config_to_mapping(expected))),
    ):
        # Replace platform defaults after VllmConfig initialization so hashing
        # needs only native IR providers, without loading device kernels/models.
        host.kernel_config.ir_op_priority = IrOpPriorityConfig(
            rms_norm=["native"],
            fused_add_rms_norm=["native"],
            gelu_and_mul_sparse=["native"],
        )
        # Both entry paths may already have a cached parse before writeback.
        GRConfig.from_vllm_config(host)
        monkeypatch.setattr(
            arg_utils_gr, "origin_create_engine_config", mock.Mock(return_value=host)
        )
        host.scheduler_config.async_scheduling = True
        assert arg_utils_gr.create_engine_config(engine_args) is host
        assert GRConfig.from_vllm_config(host) == expected
        assert isinstance(host.additional_config, dict)
        assert host.additional_config["other_plugin"] is unrelated

    assert raw == original_raw
    assert offline.additional_config == online.additional_config
    try:
        from vllm.config.utils import hash_config
    except ImportError:
        # vLLM 0.30 exposes hashing on the config objects.
        assert offline.compute_hash() == online.compute_hash()
    else:
        assert hash_config(offline) == hash_config(online)


@pytest.mark.parametrize("device", ["cuda", "npu"])  # type: ignore[misc]
def test_benchmark_server_command_uses_canonical_attention_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    import huggingface_hub.constants
    import torch
    from vllm.config.compilation import CompilationConfig, CUDAGraphMode
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_gr.engine import arg_utils_gr
    from vllm_gr.entrypoints.cli.main import _add_mode_option, _mode_arguments
    from vllm_gr.entrypoints.cli.serve import GRServeSubcommand
    from vllm_gr.entrypoints.cli.serve_config import GRArgumentParser

    table = fixed_beam_mapping(str(tmp_path / "table.safetensors"))["gr"]["constraint_table"]
    table["backend"] = "platform" if device == "npu" else device
    overrides = {
        "constraint_table": table,
        "beam_width": [128] * 3,
        "max_decode_steps": 3,
        "beam_graph_enabled": device == "cuda",
        "worker_decision": True,
        "candidate_width": [128] * 3,
    }

    from tests.e2e.test_onerec_video_benchmark import server_command

    argv = server_command(str(tmp_path), 7000, overrides)[1:]
    parser = GRArgumentParser()
    serve = GRServeSubcommand()
    child = serve.subparser_init(parser.add_subparsers(dest="subparser"))
    _add_mode_option(child)
    assert argv[:2] == ["-m", "vllm_gr.entrypoints.cli.main"]
    selected, serve_argv = _mode_arguments(argv[2:])
    assert selected
    args = parser.parse_args(serve_argv)
    # Completions clients render task templates locally before sending prompts.
    assert args.chat_template is None
    assert "--default-chat-template-kwargs" not in serve_argv
    serve.validate(args)
    # ServeSubcommand.cmd normally normalizes the positional model before
    # constructing EngineArgs. Keep this config-only test local and offline.
    args.model = args.model_tag
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    engine_args = EngineArgs.from_cli_args(serve.prepare_args(args)[0])
    assert engine_args.model == str(tmp_path)
    config = SimpleNamespace(
        additional_config={},
        attention_config=engine_args.attention_config,
        scheduler_config=SchedulerConfigStub(
            async_scheduling=args.async_scheduling,
            enable_chunked_prefill=args.enable_chunked_prefill,
            max_num_batched_tokens=8192,
        ),
        cache_config=SimpleNamespace(block_size=16, user_specified_block_size=False),
        model_config=SimpleNamespace(
            is_hybrid=False,
            dtype=torch.float16,
            enforce_eager=False,
            hf_config=SimpleNamespace(num_key_value_heads=8, head_dim=128),
            get_head_size=lambda: 128,
        ),
        compilation_config=CompilationConfig(cudagraph_mode=CUDAGraphMode.NONE),
    )
    monkeypatch.setattr(arg_utils_gr, "origin_create_engine_config", lambda *a: config)
    monkeypatch.setattr(arg_utils_gr, "get_current_gr_platform", lambda: test_platform(device))

    result = arg_utils_gr.create_engine_config(engine_args)

    assert result.attention_config.backend is AttentionBackendEnum.CUSTOM
    # Suffix fusion must leave hardware-dependent prefix selection automatic.
    assert result.attention_config.flash_attn_version is None
    assert result.additional_config[GR_CONFIG_KEY].get("attention_backend") is None
    assert (
        result.additional_config[GR_CONFIG_KEY]["gr"]["constraint_table"]["backend"]
        == table["backend"]
    )


def test_engine_creation_serializes_cuda_decision_defaults(tmp_path: Path) -> None:
    from vllm_gr.engine.arg_utils_gr import create_engine_config

    vllm_config = config_host()
    raw = fixed_beam_mapping(str(tmp_path / "table.safetensors"))
    engine_args = engine_args_from_file(tmp_path, raw)

    with (
        mock.patch(
            "vllm_gr.engine.arg_utils_gr.origin_create_engine_config",
            return_value=vllm_config,
        ),
        mock.patch(
            "vllm_gr.engine.arg_utils_gr.get_current_gr_platform",
            return_value=test_platform("cuda"),
        ),
    ):
        assert create_engine_config(engine_args) is vllm_config

    payload = vllm_config.additional_config[GR_CONFIG_KEY]
    assert payload["gr"]["worker_decision"] is True
    assert "engine_driven" not in payload["gr"]
    assert parse_gr_config(vllm_config).beam_worker_decision is True


def test_serve_parser_omits_removed_flags() -> None:
    parser = _parser()._subparsers._group_actions[0].choices["serve"]

    for flag in (
        "--catalog-path",
        "--constraint-backend",
        "--constrained-generation",
        "--no-constrained-generation",
        "--beam-engine-driven",
        "--no-beam-engine-driven",
    ):
        assert flag not in parser._option_string_actions


def _parser() -> Any:
    from vllm_gr.entrypoints.cli.serve import GRServeSubcommand
    from vllm_gr.entrypoints.cli.serve_config import GRArgumentParser

    parser = GRArgumentParser()
    from vllm_gr.entrypoints.cli.main import _add_mode_option

    child = GRServeSubcommand().subparser_init(parser.add_subparsers(dest="subparser"))
    _add_mode_option(child)
    return parser


def _serve_engine_args(monkeypatch: pytest.MonkeyPatch, args: Any) -> Any:
    from vllm.engine.arg_utils import EngineArgs
    from vllm.entrypoints.cli import serve

    from vllm_gr.entrypoints.cli.serve import GRServeSubcommand

    captured: list[Any] = []

    async def run_server(parsed: Any) -> None:
        captured.append(EngineArgs.from_cli_args(parsed))

    # Native serve resolves model_tag before constructing EngineArgs.
    with monkeypatch.context() as patch:
        patch.setattr(serve, "run_server", run_server)
        patch.setenv("VLLM_USE_RUST_FRONTEND", "0")
        GRServeSubcommand.cmd(args)
    assert len(captured) == 1
    return captured[0]


@pytest.mark.parametrize("value, expected", [("4k", 4000), ("auto", -1), ("null", None)])  # type: ignore[misc]
def test_native_yaml_types_match_cli_and_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str, expected: int | None
) -> None:
    path = tmp_path / "engine.yaml"
    path.write_text(
        f"max-model-len: {value}\nenable-chunked-prefill: false\nignore-patterns: []\ngr: {{}}\n"
    )
    parser = _parser()
    cli = parser.parse_args(["serve", str(tmp_path), "--config", str(path)])
    args = prepared_engine_args(model=str(tmp_path), config=path)
    assert cli.max_model_len == args.max_model_len == expected
    assert cli.enable_chunked_prefill is args.enable_chunked_prefill is False
    assert cli.ignore_patterns == args.ignore_patterns == []
    explicit = prepared_engine_args(model=str(tmp_path), config=path, max_model_len=2048)
    cli_explicit = parser.parse_args(
        ["serve", str(tmp_path), "--config", str(path), "--max-model-len", "2048"]
    )
    assert explicit.max_model_len == cli_explicit.max_model_len == 2048
    # A parser may serve multiple invocations without retaining a prior YAML.
    fresh = parser.parse_args(["serve", str(tmp_path)])
    assert fresh.max_model_len == 8192
    from_cli = _serve_engine_args(monkeypatch, cli)
    assert from_cli.max_model_len == expected
    assert from_cli.model == str(tmp_path)


@pytest.mark.parametrize("selector", ["flash_wide", "flash_sliced"])  # type: ignore[misc]
def test_topk_selection_reaches_cli_and_python_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selector: str
) -> None:
    settings = {"constraint_mode": "none", "topk_select": selector}
    cli = _parser().parse_args(["serve", str(tmp_path), "--gr-config", json.dumps(settings)])
    cli_args = _serve_engine_args(monkeypatch, cli)
    python_args = prepared_engine_args(model=str(tmp_path), gr=settings)
    for args in (cli_args, python_args):
        assert GRConfig.from_vllm_config(args).deployment.topk_select == selector


def test_import_null_clears_value_and_invalid_native_value_names_field(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text("max-model-len: 4k\n")
    path = tmp_path / "engine.yaml"
    path.write_text("import: ./base.yaml\nmax-model-len: null\ngr: {}\n")
    parser = _parser()
    assert prepared_engine_args(model=str(tmp_path), config=path).max_model_len is None
    assert parser.parse_args(["serve", str(tmp_path), "--config", str(path)]).max_model_len is None
    path.write_text("max-model-len: invalid\ngr: {}\n")
    with pytest.raises(ValueError, match="max-model-len"):
        prepared_engine_args(model=str(tmp_path), config=path)
    with pytest.raises(ValueError, match="max-model-len"):
        parser.parse_args(["serve", str(tmp_path), "--config", str(path)])


@pytest.mark.parametrize("explicit", [False, True])  # type: ignore[misc]
def test_cli_budget_provenance_preserves_explicit_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit: bool
) -> None:
    parser = _parser()
    argv = ["serve", str(tmp_path), "--max-model-len", "16384", "--no-enable-chunked-prefill"]
    kwargs: dict[str, Any] = {"max_num_batched_tokens": 8192} if explicit else {}
    if explicit:
        argv += ["--max-num-batched-tokens", "8192"]
    cli = _serve_engine_args(monkeypatch, parser.parse_args(argv))
    assert cli.model == str(tmp_path)
    python = prepared_engine_args(
        model=str(tmp_path), gr={}, max_model_len=16384, enable_chunked_prefill=False, **kwargs
    )
    assert (
        cli.max_num_batched_tokens == python.max_num_batched_tokens == (8192 if explicit else 16384)
    )


def test_native_engine_does_not_inherit_gr_defaults_or_parallelism_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.engine.arg_utils import EngineArgs

    from vllm_gr.engine import arg_utils_gr

    monkeypatch.setattr(arg_utils_gr, "get_current_gr_platform", lambda: test_platform("cuda"))

    def native_config(args: Any, *unused: Any) -> Any:
        return SimpleNamespace(
            additional_config={},
            scheduler_config=SimpleNamespace(async_scheduling=True, max_num_seqs=8),
            parallel_config=SimpleNamespace(tensor_parallel_size=args.tensor_parallel_size),
        )

    monkeypatch.setattr(arg_utils_gr, "origin_create_engine_config", native_config)
    native = EngineArgs(model=str(tmp_path), tensor_parallel_size=2)
    assert not native.additional_config
    from vllm_gr.engine import startup

    with mock.patch.object(
        startup, "resolve_native_settings", wraps=startup.resolve_native_settings
    ) as resolve:
        native_host = arg_utils_gr.create_engine_config(native)
        resolve.assert_not_called()
    assert native_host.additional_config == {}
    assert GRConfig.from_vllm_config(native_host).beam_max_width is None
    gr = prepared_engine_args(model=str(tmp_path), tensor_parallel_size=2, gr={})
    assert "vllm_gr" in gr.additional_config and gr.max_model_len == 8192
    with pytest.raises(ValueError, match="TP/PP/DP/DCP/PCP=1"):
        arg_utils_gr.create_engine_config(gr)


@pytest.mark.parametrize(
    "overrides",
    [
        ["--gr-config", '{"result_width":2}'],
        ["--gr.result_width", "2"],
    ],
)  # type: ignore[misc]
def test_gr_dispatcher_separates_mode_and_json_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: list[str]
) -> None:
    import sys

    from vllm.engine.arg_utils import EngineArgs
    from vllm.entrypoints.cli import serve as native_serve

    from vllm_gr.entrypoints.cli import main
    from vllm_gr.entrypoints.cli.serve import GRServeSubcommand

    captured: list[Any] = []

    async def capture_server(args: Any) -> None:
        captured.append(args)

    # Keep ServeSubcommand.cmd's positional model handling in the test.
    monkeypatch.setattr(native_serve, "run_server", capture_server)
    monkeypatch.setattr(GRServeSubcommand, "validate", lambda *args: None)
    monkeypatch.setattr(sys, "argv", ["vllm", "serve", str(tmp_path), "--gr", *overrides])
    main.dispatch_main()
    assert len(captured) == 1
    assert captured[0]._gr_mode is True
    assert captured[0].gr == [{"result_width": 2}]
    args = EngineArgs.from_cli_args(captured[0])
    assert args.model == str(tmp_path)
    assert GRConfig.from_vllm_config(args).deployment.result_width == 2


@pytest.mark.parametrize("worker_decision", [None, False, True])  # type: ignore[misc]
def test_npu_sid_stage_vocab_resolves_auto_before_validation(
    worker_decision: bool | None,
) -> None:
    from vllm_gr.config.parser import resolve_startup_config
    from vllm_gr.engine import arg_utils_gr

    defaults = arg_utils_gr._beam_worker_decision_default(
        test_platform("npu"), beam_width_configured=True, worker_decision=None
    )
    settings = {"sid_stage_vocab": True}
    if worker_decision is not None:
        settings["worker_decision"] = worker_decision
    if worker_decision is False:
        with pytest.raises(ValueError, match="worker_decision"):
            resolve_startup_config({}, settings, worker_decision_default=defaults)[0]
    else:
        config = resolve_startup_config({}, settings, worker_decision_default=defaults)[0]
        assert config.beam_sid_stage_vocab and config.beam_worker_decision is True


@pytest.mark.parametrize("explicit", [False, True])  # type: ignore[misc]
def test_grllm_resolves_native_settings_once_with_explicit_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit: bool
) -> None:
    from vllm.engine.arg_utils import EngineArgs

    from vllm_gr import plugin
    from vllm_gr.entrypoints import gr as frontend

    path = tmp_path / "engine.yaml"
    path.write_text(f"model: {tmp_path}\nmax-model-len: 4k\ndtype: bfloat16\ngr: {{}}\n")
    captured: list[Any] = []

    def native_llm(self: Any, model: str, dtype: str = "auto", **kwargs: Any) -> None:
        captured.append(EngineArgs(model=model, dtype=dtype, **kwargs))
        self.llm_engine = SimpleNamespace(vllm_config=SimpleNamespace(additional_config={}))

    monkeypatch.setattr(frontend.LLM, "__init__", native_llm)
    monkeypatch.setattr(frontend, "_install_renderer_eos_token_id_cache", lambda: None)
    monkeypatch.setattr(plugin, "initialize_runtime", lambda: None)
    from vllm_gr.engine import startup

    with mock.patch.object(
        startup, "resolve_native_settings", wraps=startup.resolve_native_settings
    ) as resolve:
        frontend.GRLLM(config=path, **({"max_model_len": 6144} if explicit else {}))
        assert resolve.call_count == 1
    assert captured[0].model == str(tmp_path)
    assert captured[0].dtype == "bfloat16"
    assert captured[0].max_model_len == (6144 if explicit else 4000)


@pytest.mark.parametrize(  # type: ignore[misc]
    "argv,launcher",
    [(["--headless"], "run_headless"), (["--api-server-count", "2"], "run_multi_api_server")],
)
def test_native_launchers_receive_prepared_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str], launcher: str
) -> None:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.cli import serve

    from vllm_gr.entrypoints.cli.serve import GRServeSubcommand

    parsed = _parser().parse_args(
        ["serve", str(tmp_path), *argv, "--gr-config", '{"result_width": 2, "admin_port": 9123}']
    )
    observed = []

    def launch(args: Any) -> None:
        engine_args = AsyncEngineArgs.from_cli_args(args)
        observed.append(GRConfig.from_vllm_config(engine_args))
        assert "admin_port" not in engine_args.additional_config["vllm_gr"]["gr"]

    monkeypatch.setattr(serve, launcher, launch)
    GRServeSubcommand.cmd(parsed)
    assert len(observed) == 1 and observed[0].deployment.result_width == 2


@pytest.mark.parametrize("extra", [{"vllm_gr": {}}, {"vllm_gr_beam_max_width": 8}])  # type: ignore[misc]
def test_driver_rejects_inline_settings(extra: Any) -> None:
    from vllm_gr.engine.startup import prepare_engine_settings

    with pytest.raises(ValueError, match="--config"):
        prepare_engine_settings(None, {"additional_config": extra}, {})


def test_gr_runtime_rejects_multimodal_models() -> None:
    from vllm_gr.config.execution import validate_gr_execution_runtime

    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True),
        model_config=SimpleNamespace(is_multimodal_model=True),
    )
    with pytest.raises(ValueError, match="uniform text decoder"):
        validate_gr_execution_runtime(config)
