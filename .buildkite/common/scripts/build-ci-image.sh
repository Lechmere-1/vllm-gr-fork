#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

: "${BUILDKITE_COMMIT:?Buildkite must provide the commit SHA}"

# Keep the default in sync with ci_mirror_hardwares.yml.
repository="${VLLM_GR_CI_IMAGE_REPOSITORY:-public.ecr.aws/q9t5s3a7/vllm-ci-test-repo}"
image="${repository}:vllm-gr-${BUILDKITE_COMMIT}"
dockerfile="docker/Dockerfile.ci"
builder="vllm-gr-builder"
npu_build_files=()
case "${1:-cuda}" in
  cuda)
    # Keep the production recipe and cache key unchanged during the canary.
    if [[ "${VLLM_GR_CUDA_CI_LAYERED:-0}" == 1 ]]; then
      dockerfile="docker/Dockerfile.ci.candidate"
      image="${image}-layered"
    fi
    ;;
  npu)
    image="${repository}:vllm-gr-npu-${BUILDKITE_COMMIT}-a2"
    dockerfile="docker/Dockerfile.npu.ci"
    npu_build_files=(docker/npu-ci.hcl docker/ascend/pip-install.sh docker/ascend/runtime-constraints.txt
      docker/ascend/triton-torch-cxx20.patch docker/ascend/xllm-ops-info.patch
      tools/npu/build_xllm_binding.py tools/packaging/apply_gr_cli_patch.py
      docs/cli/patches/vllm-0.36.0-gr-cli.patch)
    ;;
  *) echo "Usage: $0 [cuda|npu]" >&2; exit 2 ;;
esac

if [[ "$repository" == public.ecr.aws/* ]]; then
  aws ecr-public get-login-password --region us-east-1 \
    | docker login --username AWS --password-stdin public.ecr.aws
fi

docker buildx inspect "$builder" >/dev/null 2>&1 \
  || docker buildx create --name "$builder" --driver docker-container

if [[ "$dockerfile" == docker/Dockerfile.ci.candidate ]]; then
  if [[ -n "${VLLM_GR_CUDA_CACHE_REPOSITORY:-}" ]]; then
    exec python3 .buildkite/common/scripts/cuda_cache.py "$builder" "$image" "${@:2}"
  fi
  # Never fall back to the writable image repository for the canary cache.
  exec docker buildx build --builder "$builder" --push --progress=plain \
    --file "$dockerfile" --tag "$image" .
fi

cache_key="$(sha256sum "$dockerfile" "${dockerfile}.dockerignore" pyproject.toml setup.py \
  tools/packaging/git_version.py requirements/*.txt "${npu_build_files[@]}" | sha256sum | cut -c1-16)"
cache_ref="${repository}:vllm-gr-deps-cache-${cache_key}"
echo "Building ${image} with cache ${cache_ref}"

if [[ "${1:-cuda}" == npu ]]; then
  exec docker buildx bake --builder "$builder" --file docker/npu-ci.hcl --push \
    --progress=plain --set "npu.tags=$image" \
    --set "npu.cache-from=type=registry,ref=${cache_ref}" \
    --set "npu.cache-to=type=registry,ref=${cache_ref},mode=max,compression=zstd" npu
fi
docker buildx build --builder "$builder" --push --progress=plain \
  --cache-from "type=registry,ref=${cache_ref}" \
  --cache-to "type=registry,ref=${cache_ref},mode=max,compression=zstd" \
  --file "$dockerfile" \
  --tag "$image" \
  .
