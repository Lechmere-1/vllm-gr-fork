# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from argparse import Namespace
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError
from unittest import mock

import pytest

from tests.helpers.native_platform import native_platform
from vllm_gr.platforms import get_current_gr_platform
from vllm_gr.platforms.compat import check_vllm_runtime, require_runtime_version
from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform


class _FakeAscendPlatform(AscendGRPlatform.native_platform_type):  # type: ignore[misc]
    pass


def test_environment_checks_only_vllm_on_non_npu() -> None:
    from tests.helpers.cuda_platform import CudaGRPlatform

    platform = native_platform("CUDA", "cuda")
    with (
        mock.patch("vllm.platforms.current_platform", platform),
        mock.patch(
            "vllm_gr.platforms.compat.check_vllm_runtime", return_value={"vllm": "0.36.0"}
        ) as check_versions,
        mock.patch("vllm_gr.platforms.npu.gr_platform.check_runtime") as check_ascend,
    ):
        assert get_current_gr_platform().check_environment() == {
            "vllm": "0.36.0",
            "platform": "cuda",
        }
        assert isinstance(get_current_gr_platform(), CudaGRPlatform)

    check_versions.assert_called_once_with()
    check_ascend.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_environment_rejects_unknown_platform_without_cuda_fallback() -> None:
    from vllm_gr.platforms.errors import UnsupportedBackendError

    with (
        mock.patch(
            "vllm.platforms.current_platform",
            native_platform("UNSPECIFIED", "unknown"),
        ),
        mock.patch("vllm_gr.platforms.compat.check_vllm_runtime") as check_versions,
        pytest.raises(UnsupportedBackendError, match="unknown"),
    ):
        get_current_gr_platform().check_environment()
    check_versions.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("versions", "check", "expected"),
    [
        (
            {"vllm": "0.36.0+empty"},
            lambda: require_runtime_version("vllm", "0.36.0"),
            "0.36.0+empty",
        ),
        ({"vllm": "0.36.0+cu130"}, check_vllm_runtime, {"vllm": "0.36.0+cu130"}),
    ],
    ids=["native-npu-local-suffix", "core-local-suffix"],
)
def test_supported_runtime_version_keeps_the_local_suffix(
    versions: dict[str, str], check: Callable[[], object], expected: object
) -> None:
    with mock.patch(
        "vllm_gr.platforms.compat.metadata.version",
        side_effect=lambda name: versions[name],
    ):
        assert check() == expected


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "installed",
    ["0.34.0", "0.36.0rc0+empty", "0.36.0rc1", "0.36.0rc2", "0.36+vendor", "0.36.1"],
    ids=["older", "rc0-local", "rc1", "rc2", "shortened", "newer"],
)
def test_rejects_unsupported_vllm_versions(installed: str) -> None:
    with (
        mock.patch("vllm_gr.platforms.compat.metadata.version", return_value=installed),
        pytest.raises(RuntimeError, match=r"required 0\.36\.0\.$"),
    ):
        check_vllm_runtime()


@pytest.mark.l1  # type: ignore[misc]
def test_require_npu_accepts_external_platform_on_native_ascend() -> None:
    from vllm_gr.entrypoints.cli.check_env import CheckEnvSubcommand
    from vllm_gr.platforms.interface import GRPlatform

    class ExternalPlatform(GRPlatform):  # type: ignore[misc]
        backend_id = "vendor-ascend"
        check_environment = mock.Mock(return_value={"platform": "vendor-ascend"})

    external = ExternalPlatform()
    with (
        mock.patch("vllm.platforms.current_platform", native_platform("OOT", "npu")),
        mock.patch("vllm_gr.platforms.get_current_gr_platform", return_value=external),
    ):
        CheckEnvSubcommand.cmd(Namespace(npu=True))
    external.check_environment.assert_called_once_with()


@pytest.mark.l1  # type: ignore[misc]
def test_check_env_cli_uses_shared_runtime_checks(capsys: pytest.CaptureFixture[str]) -> None:
    from vllm_gr.entrypoints.cli.check_env import CheckEnvSubcommand

    versions = {"vllm": "0.36.0+local"}
    platform = native_platform("CUDA", "cuda")

    def version(name: str) -> str:
        if name not in versions:
            raise PackageNotFoundError(name)
        return versions[name]

    with (
        mock.patch("vllm.platforms.current_platform", platform),
        mock.patch("vllm_gr.platforms.compat.metadata.version", side_effect=version),
    ):
        CheckEnvSubcommand.cmd(Namespace(npu=False))

    report = capsys.readouterr().out
    assert "environment check passed" in report
    assert "platform: cuda" in report
    for name, installed in versions.items():
        assert f"{name}: {installed}" in report


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("platform_enum", "placement", "require_npu", "message"),
    [
        ("TPU", "tpu", False, "TPU"),
        ("OOT", "npu", False, "OOT"),
        ("CUDA", "cuda", True, "--npu requires the native Ascend platform"),
    ],
)
def test_check_env_cli_rejects_unsupported_native_identity(
    monkeypatch: pytest.MonkeyPatch,
    platform_enum: str,
    placement: str,
    require_npu: bool,
    message: str,
) -> None:
    import vllm.platforms

    from vllm_gr.entrypoints.cli.check_env import CheckEnvSubcommand

    native = native_platform(platform_enum, "foreign" if platform_enum == "OOT" else placement)
    native.device_type = placement
    monkeypatch.setattr(vllm.platforms, "current_platform", native)
    with pytest.raises(RuntimeError, match=message):
        CheckEnvSubcommand.cmd(Namespace(npu=require_npu))


pytestmark = pytest.mark.cpu_test
