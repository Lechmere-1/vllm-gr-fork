# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Plan and run the layered CUDA build with an optional shared registry cache."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from string import ascii_lowercase, digits
from typing import Any
from urllib.parse import unquote, urlsplit

RECIPE = Path("docker/Dockerfile.ci.candidate")
PLATFORM = "linux/amd64"
CACHE_REPO = "VLLM_GR_CUDA_CACHE_REPOSITORY"
IMAGE_STEP = "cuda-image-build"


def main_push() -> bool:
    env = os.environ
    return (
        env.get("BUILDKITE_ORGANIZATION_SLUG") == "vllm"
        and env.get("BUILDKITE_PIPELINE_SLUG") == "vllm-gr"
        and env.get("BUILDKITE_BRANCH") == "main"
        and env.get("BUILDKITE_PULL_REQUEST") == "false"
        and env.get("BUILDKITE_SOURCE") == "webhook"
        and env.get("BUILDKITE_GITHUB_EVENT") == "push"
        and not env.get("BUILDKITE_TAG")
        and not env.get("BUILDKITE_REBUILT_FROM_BUILD_ID")
    )


def resolve(ref: str) -> tuple[str | None, frozenset[str]]:
    """Pin the manifest and collect layer digests from the same registry read."""
    try:
        raw = subprocess.run(
            ["docker", "buildx", "imagetools", "inspect", "--raw", ref],
            capture_output=True,
            check=True,
            timeout=30,
        ).stdout
        manifest = json.loads(raw)
        if isinstance(manifest, dict) and manifest.get("schemaVersion") == 2:
            # Older BuildKit indexes put layers and the cache config together.
            descriptors = manifest.get("layers", manifest.get("manifests", []))
            if isinstance(descriptors, list):
                layers = frozenset(
                    item["digest"]
                    for item in descriptors
                    if isinstance(item, dict)
                    and isinstance(item.get("digest"), str)
                    and item.get("mediaType") != "application/vnd.buildkit.cacheconfig.v0"
                )
                return "sha256:" + hashlib.sha256(raw).hexdigest(), layers
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    print(f"Cannot resolve {ref}. Continuing without this cache.", file=sys.stderr)
    return None, frozenset()


def base_image() -> str:
    return next(
        line.split("=", 1)[1]
        for line in RECIPE.read_text().splitlines()
        if line.startswith("ARG CUDA_BASE=")
    )


def dependency_key(base_digest: str) -> str:
    # The recipe pins the Python minor. requirements/cuda.txt pins vLLM.
    inputs = [RECIPE, Path(f"{RECIPE}.dockerignore"), Path("pyproject.toml")]
    inputs.extend(sorted(p for p in Path("requirements").rglob("*") if p.is_file()))
    key = hashlib.sha256(f"{PLATFORM}\n{base_digest}\n".encode())
    for path in inputs:
        key.update(path.as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return key.hexdigest()


def configure_publisher(steps: list[Any]) -> None:
    """Bind the writer to the exact base and dependency key used for its lock."""
    if not main_push() or os.getenv("VLLM_GR_CUDA_CI_LAYERED") != "1" or not os.getenv(CACHE_REPO):
        return
    for step in steps:
        if isinstance(step, dict) and step.get("key") == IMAGE_STEP:
            digest, _ = resolve(base_image())
            if digest:
                key = dependency_key(digest)
                step["concurrency"] = 1
                step["concurrency_group"] = f"vllm-gr/cuda-cache/{key}"
                step["command"] += f" cuda {digest} {key}"
            return


def cache_args(image: str, lock: list[str]) -> tuple[list[str], dict[str, Any], frozenset[str]]:
    repo = os.environ[CACHE_REPO]
    registry, _, path = repo.partition("/")
    host, colon, port = registry.partition(":")
    allowed = set(ascii_lowercase + digits)
    if (
        not host
        or set(host) - allowed - {".", "-"}
        or (colon and not port.isdecimal())
        or any(
            not part or part[0] not in allowed or set(part) - allowed - {".", "_", "-"}
            for part in path.split("/")
        )
        or repo == image.rsplit(":", 1)[0]
    ):
        raise ValueError(f"{CACHE_REPO} must name a separate, untagged registry repository")

    writer = main_push() and os.getenv("BUILDKITE_STEP_KEY") == IMAGE_STEP and len(lock) == 2
    base = base_image()
    digest = lock[0] if writer else resolve(base)[0]
    algorithm, _, value = (digest or "").partition(":")
    if algorithm != "sha256" or len(value) != 64 or set(value) - set(digits + "abcdef"):
        return [], {"publish": False, "key": None, "import_digest": None}, frozenset()
    key = dependency_key(digest)
    publish = writer and lock[1] == key
    tag = f"{repo}:cuda-{key}"
    imported, layers = resolve(tag)
    args = ["--build-arg", f"CUDA_BASE={base}@{digest}"]
    if imported:
        args.extend(["--cache-from", f"type=registry,ref={repo}@{imported}"])
    if publish:
        args.extend(
            ["--cache-to", f"type=registry,ref={tag},mode=max,compression=zstd,ignore-error=true"]
        )
    summary = {"key": key, "base_digest": digest, "import_digest": imported, "publish": publish}
    return args, summary, layers


def late_cache_read_error(
    message: str,
    layers: frozenset[str],
    incomplete: dict[str, dict[str, Any]],
    cached: set[str],
) -> bool:
    # An image push can fetch a source blob when cross-repository mounting fails.
    # Match the GET target before considering the outer "failed to push" error.
    # Go's HTTP client quotes the URL on transport errors (Get "https://...").
    _, get, target = message.partition('Get "')
    if not get:
        _, get, target = message.partition("GET ")
    if get:
        host, _, path = os.environ[CACHE_REPO].partition("/")
        blobs = f"{host}/v2/{path}/blobs/"
        url = target.removeprefix("request to ").partition('"')[0].partition(": ")[0]
        if url.startswith((f"https://{blobs}", f"http://{blobs}")):
            return True
        # Exclude other registry APIs (/v2/<repo>/blobs/<digest>). Distribution
        # redirects can point to /docker/registry/v2/blobs/sha256/<prefix>/<hex>/data.
        path_parts = unquote(urlsplit(url).path).strip("/").split("/")
        registry_blob = "v2" in path_parts[:-3] and path_parts[-2] == "blobs"
        if "httpReadSeeker" not in message or registry_blob:
            return False
        return any(
            status.get("vertex") in cached
            and (digest in path_parts or digest.removeprefix("sha256:") in path_parts)
            for digest, status in incomplete.items()
        )

    # A short read can omit both the URL and the digest. Match both byte counts
    # against the last progress update for a layer in the pinned manifest.
    if "short read:" in message:
        return any(
            f"short read: expected {status['total']} bytes but got {status['current']}:" in message
            for status in incomplete.values()
        )
    ref, invalid, sizes = message.partition(" failed size validation: ")
    if invalid:
        return any(
            ref.endswith(f'"layer-{digest}"')
            and sizes.partition(":")[0].strip() == f"{status['current']} != {status['total']}"
            for digest, status in incomplete.items()
        )

    # A corrupt download can fail verification without a URL. Only the
    # expected digest identifies the layer BuildKit was trying to read.
    _, mismatch, details = message.partition("unexpected commit digest ")
    if mismatch:
        expected = details.partition(", expected ")[2].partition(": ")[0].strip()
        return expected in layers

    # On a 404 containerd can replace the URL with just the descriptor.
    _, found, descriptor = message.partition("could not fetch content descriptor ")
    if found:
        return "httpReadSeeker" in message and descriptor.partition(" ")[0] in layers
    return (
        "failed to push" not in message
        and "failed to load cache key" in message
        and "httpReadSeeker" in message
    )


def progress(lines: Iterable[str], layers: frozenset[str] = frozenset()) -> dict[str, Any]:
    """Keep the build log readable and retain overlapping BuildKit intervals."""
    stages: dict[str, dict[str, str]] = {"cuda-deps": {}, "cuda-ci": {}}
    phases: dict[str, dict[str, str]] = {}
    pushed: dict[str, int] = {}
    incomplete: dict[str, dict[str, Any]] = {}
    cached: set[str] = set()
    import_status = "unknown"
    terminal_error = ""

    def record_phase(name: str, update: dict[str, Any]) -> None:
        # Hit, download and extraction can each complete the same vertex.
        # Trim the UTC suffix for comparison when fractional precision varies.
        span = phases.setdefault(name, {})
        for key, bound in (("started", min), ("completed", max)):
            if value := update.get(key):
                span[key] = bound(span.get(key, value), value, key=lambda t: t.removesuffix("Z"))

    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        if not isinstance(event, dict):
            print(line, end="", flush=True)
            if line.startswith("ERROR:"):
                terminal_error = line
            continue
        for log in event.get("logs", []) + event.get("warnings", []):
            data = log.get("data") or log.get("short", "")
            print(base64.b64decode(data).decode(errors="replace"), end="", flush=True)
        for vertex in event.get("vertexes", []):
            name = vertex.get("name", "")
            if vertex.get("cached") and vertex.get("digest"):
                cached.add(vertex["digest"])
            # A warm local builder can finish with all hits after a failed import.
            if name.startswith("importing cache manifest"):
                if vertex.get("error"):
                    import_status = "failed"
                elif (
                    vertex.get("completed")
                    and not vertex.get("skipped")
                    and import_status != "failed"
                ):
                    import_status = "success"
            if vertex.get("error"):
                print(vertex["error"], flush=True)
            if not vertex.get("completed"):
                if vertex.get("started"):
                    print(name, flush=True)
                continue
            prefix, _, instruction = name.partition("] ")
            stage = next((s for s in prefix.lstrip("[").split() if s in stages), None)
            if stage and instruction.startswith(("RUN ", "COPY ")):
                if not vertex.get("skipped") and not vertex.get("error"):
                    # Download and extraction updates can omit a previous hit.
                    hits = stages[stage]
                    digest = vertex["digest"]
                    if vertex.get("cached"):
                        hits[digest] = "hit"
                    else:
                        hits.setdefault(digest, "miss")
            elif not name.startswith(("exporting ", "importing cache")):
                continue
            if vertex.get("started"):
                record_phase(name, vertex)
        for status in event.get("statuses", []):
            digest = status["id"]
            if digest in layers:
                if status.get("total", 0) > 0 and status["current"] != status["total"]:
                    incomplete[digest] = status
                else:
                    incomplete.pop(digest, None)
            name = status.get("name") or status["id"]
            if name.startswith(("exporting layers", "pushing layers", "pushing manifest")):
                if status.get("completed"):
                    record_phase(name, status)
                if name.startswith("pushing layers") and status.get("total", 0) > 0:
                    pushed[status["id"]] = status["current"]
    return {
        "stages": {
            stage: ("miss" if "miss" in hits.values() else "hit" if hits else None)
            for stage, hits in stages.items()
        },
        "phases": phases,
        "push_bytes": sum(pushed.values()) if pushed else None,
        "import_status": import_status,
        "cache_read_error": late_cache_read_error(terminal_error, layers, incomplete, cached),
    }


def export_digest(metadata: Path) -> str | None:
    # Buildx versions can expose the OCI descriptor as a JSON string or object.
    try:
        descriptor = json.loads(metadata.read_bytes()).get("cache.manifest", {})
        if isinstance(descriptor, str):
            descriptor = json.loads(descriptor)
        if isinstance(descriptor, dict):
            return descriptor.get("digest")
    except (OSError, ValueError):
        pass
    return None


def run_build(
    builder: str,
    image: str,
    args: list[str],
    summary: dict[str, Any],
    layers: frozenset[str] = frozenset(),
) -> int:
    with tempfile.TemporaryDirectory() as directory:
        metadata = Path(directory) / "build.json"
        command = [
            "docker",
            "buildx",
            "build",
            "--builder",
            builder,
            "--push",
            "--progress=rawjson",
            "--metadata-file",
            str(metadata),
            "--platform",
            PLATFORM,
            "--file",
            str(RECIPE),
            "--tag",
            image,
            *args,
            ".",
        ]
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        ) as process:
            assert process.stdout is not None
            summary.update(progress(process.stdout, layers))
        if not summary["import_digest"]:
            summary["import_status"] = "not_requested"
        summary["export_digest"] = None
        if summary["publish"] and not process.returncode:
            summary["export_digest"] = export_digest(metadata)
        summary["exit_code"] = process.returncode
        print("CUDA cache " + json.dumps(summary, sort_keys=True))
        return process.returncode


def build(builder: str, image: str, *lock: str) -> int:
    args, summary, layers = cache_args(image, list(lock))
    result = run_build(builder, image, args, summary, layers)
    if result and summary["import_digest"] and summary["cache_read_error"]:
        print("Retrying once without the unreadable cache.", file=sys.stderr)
        index = args.index("--cache-from")
        args[index : index + 2] = ["--no-cache"]
        summary["import_digest"] = None
        return run_build(builder, image, args, summary)
    return result


if __name__ == "__main__":
    raise SystemExit(build(*sys.argv[1:]))
