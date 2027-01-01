#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
set -Eeuo pipefail
set +f  # Enumerate packaged adapters and the wheel even under bash -f.
log() { printf '[ops-rec] %s\n' "$*"; }
die() { printf '[ops-rec] ERROR: %s\n' "$*" >&2; exit 1; }
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
OPS_REC_REPOSITORY="${OPS_REC_REPOSITORY:-https://gitcode.com/Ascend/ops-rec.git}"
OPS_REC_PIN="${OPS_REC_REVISION:-9203d49180cde30684038a97c7f65a40b17378ea}"
# The installer keeps one checkout per pinned revision, so a new pin never
# meets a directory that holds another one. A checkout named by the caller
# must already contain the pinned revision.
ops_rec_dir_supplied=${OPS_REC_DIR+set}
OPS_REC_DIR="${OPS_REC_DIR:-${REPO_ROOT}/third_party/ops-rec-${OPS_REC_PIN:0:12}}"
# OPS_REC_SKIP_NPU_CHECK=1 is for schedulers that already selected a device.
is_npu_server() {
    if [[ "${OPS_REC_SKIP_NPU_CHECK:-0}" == "1" ]]; then
        return 0
    fi
    if command -v npu-smi >/dev/null 2>&1; then
        return 0
    fi
    if command -v python3 >/dev/null 2>&1; then
        # torch_npu loads the CANN libraries, so the toolkit environment the
        # caller named with its home must be loaded for this first import as it
        # is for the later probes, in a subshell that keeps the caller's
        # environment unchanged.
        (
            ops_rec_source_toolkit_env >&2 || true
            python3 - <<'PY' >/dev/null 2>&1
try:
    import torch
    import torch_npu  # noqa: F401
    raise SystemExit(0 if hasattr(torch, "npu") and torch.npu.is_available() else 1)
except Exception:
    raise SystemExit(1)
PY
        )
        return $?
    fi
    return 1
}
# shellcheck source=tools/npu/ops_rec_env.sh
source "${SCRIPT_DIR}/ops_rec_env.sh"
# Resolve relative toolkit paths before the build changes into the checkout.
for name in ASCEND_TOOLKIT_ENV ASCEND_TOOLKIT_HOME ASCEND_HOME_PATH; do
    if [[ -n ${!name:-} && ${!name} != /* ]]; then
        printf -v "${name}" '%s/%s' "${PWD}" "${!name}"
        export "${name?}"
    fi
done
# An explicit variant list reaches the import probe, the build command and the
# marker comparison. Canonicalize it once so that A2, atlas_a2 and a list with
# spaces name the same wheel; the upstream build accepts canonical names only.
normalize_ops_rec_socs_request() {
    [[ -n ${OPS_REC_SOCS:-} ]] || return 0
    require_ops_rec_socs_request || exit 1
    OPS_REC_SOCS="$(normalize_ops_rec_variants "${OPS_REC_SOCS}")" ||
        die "OPS_REC_SOCS='${OPS_REC_SOCS}' names no chip variant; use atlas_a2, atlas_a3 or atlas_950"
}
probe_ops_rec_variant() (
    command -v python3 >/dev/null 2>&1 || return 1
    # The toolkit environment sourced below can put another copy of ops_rec
    # on sys.path. Record the installed package first; the import must resolve
    # there or the probe vouches for the wrong files.
    local expected="" requested_family="${1:-}"
    expected=$(ops_rec_package_dir) || expected=""
    ops_rec_source_toolkit_env || return 1
    # Match the adapter and OPP paths before importing torch. Each probe
    # names its own family, independent of the launch shell's last choice.
    unset OPS_REC_AUTO_BUILD_VER OPS_REC_FORCE_BUILD_VER
    if [[ -n ${requested_family} ]]; then
        # The override is intentionally limited to this probe.
        # shellcheck disable=SC2030
        export OPS_REC_FORCE_BUILD_VER="${requested_family}"
        load_ops_rec_env --if-installed || return 1
    else
        load_ops_rec_env --if-installed --no-select || return 1
    fi
    python3 - "${expected}" "${requested_family}" <<'PY'
import os
import sys
import torch  # noqa: F401
import ops_rec  # noqa: F401

expected = sys.argv[1]
location = getattr(ops_rec, "__file__", None)
if not location:
    sys.exit(f"ops_rec imports from {ops_rec!r} without a file location")
package_dir = os.path.dirname(os.path.realpath(location))
if not expected or os.path.realpath(expected) != package_dir:
    sys.exit(
        f"Python imports ops_rec from {package_dir}, but the installed package "
        f"that this probe must check is {expected or 'not importable before the Ascend Toolkit environment was loaded'}; "
        "another copy of ops_rec is on sys.path, remove it before installing"
    )
# An adapter without its operator directory would leave the loader the vendor
# paths it already has, and the probe below would register the operators of
# another chip. The package must be complete for the family it is asked to
# load, when it holds adapters at all.
family = sys.argv[2]
adapters = [name for name in os.listdir(package_dir) if name.startswith("ops_rec_atlas_") and name.endswith(".so")]
if family and adapters:
    adapter = os.path.join(package_dir, f"ops_rec_{family}.so")
    operators = os.path.join(package_dir, "opp", family, "vendors")
    if not (os.path.isfile(adapter) and os.path.isdir(operators)):
        sys.exit(
            f"the ops-rec wheel in {package_dir} is incomplete: it holds adapters "
            f"but not {adapter} with the operator directory {operators}; install it again"
        )
required = {
    "cache_unshared_kv": ("cache_unshared_kv",),
    "select_unshared_kv": ("select_unshared_kv",),
    "x_attention": ("x_attention",),
    "beam_search_group": ("beam_search_group",),
    "beam_search_rec_final_select": (
        "onerec_final_beam_select",
        "beam_search_rec_final_select",
    ),
    "rec_constrained_topk": ("rec_constrained_top_k", "rec_constrained_topk"),
}
namespace = torch.ops.ops_rec
missing = [
    name
    for name, candidates in required.items()
    if not any(callable(getattr(namespace, candidate, None)) for candidate in candidates)
]
if missing:
    sys.exit(f"ops_rec is missing registered operators: {', '.join(missing)}")
# check_device() validates every preloaded module, including a custom build
# that registers all six schemas without separate adapter files.
selected = getattr(ops_rec, "_variant", None)
if family and selected != family:
    sys.exit(f"ops_rec selected {selected} instead of the requested {family}")
if not family and selected not in ("atlas_a2", "atlas_a3", "atlas_950"):
    sys.exit(f"ops_rec did not report a valid chip family in _variant: {selected!r}")
PY
)
# Build only the selected chip family unless the caller names the variants;
# a host whose chip cannot be detected requires every variant.
resolve_ops_rec_socs() {
    if [[ -n ${OPS_REC_SOCS:-} ]]; then
        normalize_ops_rec_socs_request
        return 0
    fi
    # The launch helper exports its own selection to OPS_REC_FORCE_BUILD_VER
    # and OPS_REC_AUTO_BUILD_VER. That value is recomputed from the current
    # host, so only a forced family that differs from it is an override the
    # caller asked for; otherwise the chip named by SOC_VERSION decides.
    # Read the original selection, independent of the probe subshell.
    # shellcheck disable=SC2031
    local forced="${OPS_REC_FORCE_BUILD_VER:-}"
    if [[ -n ${forced} && ${forced} != "${OPS_REC_AUTO_BUILD_VER:-}" ]]; then
        OPS_REC_SOCS="$(normalize_ops_rec_variant "${forced}")" ||
            die "OPS_REC_FORCE_BUILD_VER='${forced}' names no chip variant; use atlas_a2, atlas_a3 or atlas_950"
        return 0
    fi
    if ! OPS_REC_SOCS="$(detect_ops_rec_variant)"; then
        OPS_REC_SOCS=""
        log "Could not determine SOC. Every variant is required."
    fi
}
# Every family the wheel must serve is probed in a fresh interpreter, because
# importing ops_rec registers operators, with that family forced: the loader
# cannot select one itself before a worker binds a device. A request names the
# families; a wheel built without --socs holds one adapter per family instead.
# Which adapter a launch imports afterwards is the launch shell's decision.
probe_ops_rec() {
    local variant package_dir adapter family
    local -a requests=()
    if [[ -n ${OPS_REC_SOCS:-} ]]; then
        IFS=',' read -r -a requests <<< "${OPS_REC_SOCS}"
    elif [[ -z ${OPS_REC_BUILD_SCRIPT:-} ]]; then
        # The pinned build without --socs must cover every family. A missing
        # adapter must not silently shrink the set the marker vouches for.
        requests=(atlas_a2 atlas_a3 atlas_950)
    else
        # A custom build owns its own adapter list.
        package_dir=$(ops_rec_package_dir) || package_dir=""
        if [[ -n ${package_dir} ]]; then
            for adapter in "${package_dir}"/ops_rec_atlas_*.so; do
                [[ -f ${adapter} ]] || continue
                family="${adapter##*/ops_rec_atlas_}"
                requests+=("atlas_${family%.so}")
            done
        fi
    fi
    if [[ -z ${OPS_REC_BUILD_SCRIPT:-} ]]; then
        # A built-in wheel must carry every requested adapter, even when
        # there are no adapter files at all for load_ops_rec_env to inspect.
        package_dir=$(ops_rec_package_dir) || return 1
        for family in "${requests[@]}"; do
            if [[ ! -f ${package_dir}/ops_rec_${family}.so ]]; then
                printf 'The ops-rec wheel in %s is missing ops_rec_%s.so\n' "${package_dir}" "${family}" >&2
                return 1
            fi
        done
    elif [[ ${#requests[@]} -eq 0 ]]; then
        # A custom module can register operators without per-family adapters.
        probe_ops_rec_variant
        return
    fi
    for variant in "${requests[@]}"; do
        probe_ops_rec_variant "${variant}" || return 1
    done
}
# Run the registration and environment checks while the built-in installer
# can still put the previous wheel back. A custom build owns its replacement.
verify_ops_rec_install() (
    probe_ops_rec || die "the build command completed, but ops-rec could not be detected afterwards"
    load_ops_rec_env --if-installed --no-select || return 1
    # The built-in install still holds the target lock and can roll back
    # if the marker cannot be written. Custom builds own their provenance.
    if [[ -z "${OPS_REC_BUILD_SCRIPT:-}" ]]; then
        local package_dir
        package_dir=$(ops_rec_package_dir) || return 1
        ops_rec_stamp_build "${package_dir}" "${OPS_REC_PIN}" "${OPS_REC_SOCS:-}" ||
            die "could not record the build marker in ${package_dir}"
    fi
)
# Fail before the installed wheel is replaced when this run cannot build.
prepare_ops_rec_build() {
    if [[ -n "${OPS_REC_BUILD_SCRIPT:-}" ]]; then
        [[ -z ${OPS_REC_REVISION:-} ]] ||
            die "OPS_REC_REVISION requires the built-in build path; unset OPS_REC_BUILD_SCRIPT"
        [[ -f "${OPS_REC_BUILD_SCRIPT}" ]] || die "build script not found: ${OPS_REC_BUILD_SCRIPT}"
        return
    fi
    command -v git >/dev/null 2>&1 || die "git is required to clone ops-rec"
    if [[ -e "${OPS_REC_DIR}" && ! -d "${OPS_REC_DIR}" ]]; then
        die "ops-rec target path exists but is not a directory: ${OPS_REC_DIR}"
    fi
    if [[ ! -e "${OPS_REC_DIR}/.git" ]]; then
        if [[ -e "${OPS_REC_DIR}" && -n "$(find "${OPS_REC_DIR}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
            die "ops-rec directory is not an empty Git checkout: ${OPS_REC_DIR}"
        fi
        mkdir -p "$(dirname "${OPS_REC_DIR}")"
        log "Cloning ${OPS_REC_REPOSITORY} into ${OPS_REC_DIR}"
        git clone "${OPS_REC_REPOSITORY}" "${OPS_REC_DIR}"
        git -C "${OPS_REC_DIR}" checkout --detach "${OPS_REC_PIN}"
    else
        log "Using existing ops-rec checkout: ${OPS_REC_DIR}"
    fi
    local actual expected
    actual=$(git -C "${OPS_REC_DIR}" rev-parse --verify HEAD) || die "ops-rec checkout has no HEAD"
    expected=$(git -C "${OPS_REC_DIR}" rev-parse --verify "${OPS_REC_PIN}^{commit}") ||
        die "ops-rec revision ${OPS_REC_PIN} is missing from this checkout"
    if [[ $actual != "$expected" ]]; then
        local hint="; remove ${OPS_REC_DIR} so that it is cloned again"
        [[ -z ${ops_rec_dir_supplied} ]] ||
            hint="; check out ${OPS_REC_PIN} there, or unset OPS_REC_DIR to let the installer manage the checkout"
        die "ops-rec checkout is ${actual}; expected ${expected}${hint}"
    fi
    OPS_REC_COMMIT="${expected}"
    local ascend_toolkit_env
    ascend_toolkit_env=$(ops_rec_toolkit_script) ||
        die "Set ASCEND_TOOLKIT_ENV, ASCEND_TOOLKIT_HOME or ASCEND_HOME_PATH to locate the Ascend Toolkit"
    [[ -f "${ascend_toolkit_env}" ]] || die \
        "Ascend Toolkit environment script not found: ${ascend_toolkit_env}"
    [[ -f "${OPS_REC_DIR}/build.sh" ]] || die \
        "ops-rec build script not found: ${OPS_REC_DIR}/build.sh"
}
# Report visible edits instead of silently discarding them. Local ignore
# rules are harmless because the build reads only committed objects.
ops_rec_modified_sources() {
    local root="$1" path rel file found=0
    while IFS= read -r path; do
        rel="${path#"${root}"}"
        rel="${rel#/}"
        [[ -n "${rel}" ]] && rel="${rel}/"
        while IFS= read -r file; do
            printf '%s%s\n' "${rel}" "${file}" >&2
            found=1
        done < <(git -C "${path}" diff --name-only HEAD --;
            git -c core.excludesFile=/dev/null -C "${path}" ls-files --others --exclude-standard)
    done < <(printf '%s\n' "${root}"; git -C "${root}" submodule foreach --quiet --recursive pwd)
    return "${found}"
}
# Build from committed objects only. A clean diff misses assume-unchanged
# files, and ignored Python sources can still be packaged by build.sh.
# Use initialized repositories as object sources without changing their HEAD.
ops_rec_checkout_snapshot() {
    local root="$1" entry metadata path origin commit
    git clone --quiet --no-checkout -- "${OPS_REC_DIR}" "${root}/src"
    git -C "${root}/src" checkout --quiet --detach "${OPS_REC_COMMIT}"
    # Relative submodule URLs resolve against the upstream, not the local clone.
    if origin=$(git -C "${OPS_REC_DIR}" remote get-url origin 2>/dev/null); then
        git -C "${root}/src" remote set-url origin "${origin}"
    fi
    # Only direct gitlinks are inputs. Use each recorded SHA even if the
    # submodule's working tree or HEAD changes during the build.
    git -C "${root}/src" ls-tree -rz HEAD > "${root}/tree"
    while IFS= read -r -d '' entry; do
        [[ ${entry} == '160000 commit '* ]] || continue
        metadata="${entry%%$'\t'*}"
        path="${entry#*$'\t'}"
        commit="${metadata##* }"
        if [[ -e ${OPS_REC_DIR}/${path}/.git ]] &&
            git -C "${OPS_REC_DIR}/${path}" cat-file -e "${commit}^{commit}" 2>/dev/null; then
            git clone --quiet --no-checkout -- "${OPS_REC_DIR}/${path}" "${root}/src/${path}"
            git -C "${root}/src/${path}" checkout --quiet --detach "${commit}"
        else
            # Do not recurse into catlass's sample dependencies (including LLVM).
            git -C "${root}/src" submodule update --init --checkout -- "${path}"
        fi
    done < "${root}/tree"
}
run_build() (
    if [[ -n "${OPS_REC_BUILD_SCRIPT:-}" ]]; then
        log "Running build script: ${OPS_REC_BUILD_SCRIPT}"
        bash "${OPS_REC_BUILD_SCRIPT}"
        verify_ops_rec_install
        return
    fi
    # Patches belong in a custom build, which owns its provenance.
    ops_rec_modified_sources "${OPS_REC_DIR}" ||
        die "ops-rec checkout ${OPS_REC_DIR} has local changes to build inputs (listed above); restore or remove them before building ${OPS_REC_PIN}, or use OPS_REC_BUILD_SCRIPT for a patched build"
    local snapshot
    snapshot=$(mktemp -d "${TMPDIR:-/tmp}/ops-rec-build.XXXXXXXX")
    trap 'rm -rf -- "${snapshot}"' EXIT
    ops_rec_checkout_snapshot "${snapshot}"
    log "Sourcing Ascend Toolkit environment: $(ops_rec_toolkit_script)"
    log "Building ops-rec"
    (
        cd "${snapshot}/src"
        ops_rec_source_toolkit_env
        local -a socs_args=()
        if [[ -n ${OPS_REC_SOCS:-} ]]; then
            socs_args=(--socs "${OPS_REC_SOCS}")
        fi
        bash build.sh ${socs_args[@]+"${socs_args[@]}"}
    )
    # build.sh clears dist/ before it builds, so the wheel left behind is the
    # one this run produced. The installer installs it itself; see
    # ops_rec_install_wheel in ops_rec_env.sh for why.
    local -a wheels=("${snapshot}/src/dist/ops_rec-"*.whl)
    [[ ${#wheels[@]} -eq 1 && -f ${wheels[0]} ]] ||
        die "expected exactly one ops_rec wheel in ${snapshot}/src/dist after the build"
    log "Installing ${wheels[0]}"
    ops_rec_install_wheel "${wheels[0]}" verify_ops_rec_install ||
        die "could not install ${wheels[0]}; see the message above"
)
if ! is_npu_server; then
    if [[ -n "${ASCEND_TOOLKIT_HOME:-}" || -n "${ASCEND_HOME_PATH:-}" || -n "${ASCEND_TOOLKIT_ENV:-}" ]] \
        || compgen -G "/dev/davinci*" >/dev/null 2>&1; then
        die "Ascend NPU environment is not ready; source the CANN environment and retry"
    fi
    log "No Ascend NPU detected; skipping ops-rec installation."
    exit 0
fi
# The chip family decides which wheel may be reused, so resolve it first.
resolve_ops_rec_socs
if [[ ${OPS_REC_FORCE_REBUILD:-0} != 1 && -z ${OPS_REC_REVISION:-} ]] && probe_ops_rec; then
    # Registered operators alone do not prove that the wheel was built from the
    # pinned source for this run's chip: reuse it only when its marker names
    # that revision, covers the requested variants and carries the digest of
    # the files that are installed now.
    package_dir="$(ops_rec_package_dir)" || package_dir=""
    stamp_status=1
    if [[ -n ${package_dir} ]]; then
        stamp_status=0
        ops_rec_stamp_matches "${package_dir}" "${OPS_REC_PIN}" "${OPS_REC_SOCS:-}" ||
            stamp_status=$?
    fi
    if [[ ${stamp_status} -eq 0 ]]; then
        log "ops-rec ${OPS_REC_PIN} is already installed; nothing to do."
        exit 0
    elif [[ ${stamp_status} -eq 2 ]]; then
        log "The installed ops-rec package differs from the wheel its build marker" \
            "was written for; rebuilding it."
    else
        log "The installed ops-rec wheel was not built from ${OPS_REC_PIN}" \
            "for ${OPS_REC_SOCS:-every variant}; rebuilding it."
    fi
fi
log "Building and installing the ops-rec operator wheel."
# The checkout and the toolkit are checked before the installed wheel is
# touched, and the built-in path removes the marker only once the new wheel
# exists (see ops_rec_install_wheel): a run that cannot build leaves the
# marker that vouches for the installed wheel.
prepare_ops_rec_build
# A custom build script replaces the installed wheel by its own means, so the
# marker must stop vouching for it before the script runs.
if [[ -n ${OPS_REC_BUILD_SCRIPT:-} ]] && package_dir="$(ops_rec_package_dir)"; then
    ops_rec_forget_build "${package_dir}"
fi
run_build
log "ops-rec installation verified successfully."
