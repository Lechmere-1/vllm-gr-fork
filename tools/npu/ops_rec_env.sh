# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# shellcheck shell=bash

# Source into the shell before Python starts; CANN caches its custom-OPP
# vendor list per process. Locate the package without importing it, load its
# environment, and record or check which source revision built it.
ops_rec_package_dir() {
    if [[ -n ${OPS_REC_PKG_DIR:-} ]]; then
        printf '%s\n' "${OPS_REC_PKG_DIR}"
        return 0
    fi
    command -v python3 >/dev/null 2>&1 || return 1
    python3 -c '# vllm-gr: locate ops-rec package
import importlib.util, os
spec = importlib.util.find_spec("ops_rec")
if spec is None or not (spec.origin or spec.submodule_search_locations):
    raise SystemExit(1)
print(os.path.dirname(spec.origin) if spec.origin else next(iter(spec.submodule_search_locations)))
'
}

# Keep these aliases in sync with the pinned ops-rec loader's normalization. The
# installer uses them for --socs and the launch shell for the loader choice.
normalize_ops_rec_variant() {
    local value="${1:-}"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    value="$(printf '%s' "${value}" | tr '[:upper:]' '[:lower:]')"
    case "${value}" in
        atlas_950|atlas_a2|atlas_a3) printf '%s\n' "${value}" ;;
        a5|ascend950*) printf '%s\n' atlas_950 ;;
        a2|ascend910b*) printf '%s\n' atlas_a2 ;;
        a3|ascend910_93*) printf '%s\n' atlas_a3 ;;
        *) return 1 ;;
    esac
}

# Print the canonical list of the chip families a comma-separated request
# names: aliases resolve to their family and a family named more than once
# appears once, so that the installer, the launch shell and the build marker
# read the same request the same way. Items that name no family are skipped.
# Fails when nothing remains.
normalize_ops_rec_variants() {
    local item variant canonical=""
    local -a items=()
    IFS=',' read -r -a items <<< "${1:-}"
    for item in "${items[@]}"; do
        [[ -n "${item//[[:space:]]/}" ]] || continue
        variant="$(normalize_ops_rec_variant "${item}")" || continue
        [[ ",${canonical}," != *",${variant},"* ]] || continue
        canonical="${canonical:+${canonical},}${variant}"
    done
    [[ -n ${canonical} ]] || return 1
    printf '%s\n' "${canonical}"
}

# The adapter registers schemas at import. Dispatch also needs a separate
# vendor library for each of GR's six operators in every packaged family.
ops_rec_family_is_complete() {
    local package_dir="$1" family="$2" operator library
    local vendors="${package_dir}/opp/${family}/vendors"
    [[ -f ${package_dir}/ops_rec_${family}.so ]] || return 1
    if [[ ! -d ${vendors} ]]; then
        printf 'The ops-rec wheel in %s is incomplete: missing operator directory %s\n' "${package_dir}" "${vendors}" >&2
        return 1
    fi
    for operator in cache_unshared_kv select_unshared_kv x_attention \
        beam_search_group onerec_final_beam_select rec_constrained_top_k; do
        library="${vendors}/${operator}/op_api/lib/libcust_opapi.so"
        if [[ ! -f ${library} || ! -s ${library} ]]; then
            printf 'The ops-rec wheel in %s is incomplete: missing or empty vendor library %s\n' "${package_dir}" "${library}" >&2
            return 1
        fi
    done
}

# Fail when an item of an explicit request names no chip family. The installer
# and the launch shell reject the same input instead of dropping the item.
require_ops_rec_socs_request() {
    local item
    local -a items=()
    # read consumes one line, so never let it silently drop later entries.
    if [[ ${OPS_REC_SOCS:-} == *$'\n'* || ${OPS_REC_SOCS:-} == *$'\r'* ]]; then
        echo "OPS_REC_SOCS must be a single comma-separated line" >&2
        return 1
    fi
    IFS=',' read -r -a items <<< "${OPS_REC_SOCS:-}"
    for item in "${items[@]}"; do
        [[ -n "${item//[[:space:]]/}" ]] || continue
        normalize_ops_rec_variant "${item}" >/dev/null && continue
        printf "unknown chip variant '%s' in OPS_REC_SOCS; use atlas_a2, atlas_a3, atlas_950 or an Ascend chip name\\n" "${item}" >&2
        return 1
    done
    local forced="${OPS_REC_FORCE_BUILD_VER:-}" family requested
    # Ignore a previous automatic choice when the caller changes the request.
    if [[ -n ${forced} && ${forced} != "${OPS_REC_AUTO_BUILD_VER:-}" ]]; then
        family="$(normalize_ops_rec_variant "${forced}")" ||
            { printf "OPS_REC_FORCE_BUILD_VER='%s' names no chip variant; use atlas_a2, atlas_a3 or atlas_950\n" "${forced}" >&2; return 1; }
        requested="$(normalize_ops_rec_variants "${OPS_REC_SOCS}")" ||
            { printf "OPS_REC_SOCS='%s' names no chip variant; use atlas_a2, atlas_a3 or atlas_950\n" "${OPS_REC_SOCS}" >&2; return 1; }
        if [[ ",${requested}," != *",${family},"* ]]; then
            printf 'OPS_REC_FORCE_BUILD_VER=%s conflicts with OPS_REC_SOCS=%s; the forced family must be one of the requested families.\n' "${forced}" "${OPS_REC_SOCS}" >&2
            return 1
        fi
    fi
}

# Use the same toolkit for the build, the installation probe and launch.
# A shell that already sourced CANN may have only ASCEND_HOME_PATH.
ops_rec_toolkit_script() {
    local home="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH:-}}" script="${ASCEND_TOOLKIT_ENV:-}"
    if [[ -z ${script} ]]; then
        [[ -n ${home} ]] || return 1
        script="${home}/set_env.sh"
    fi
    [[ ${script} == /* ]] || script="${PWD}/${script}"
    printf '%s\n' "${script}"
}

ops_rec_source_toolkit_env() {
    local ascend_toolkit_env nounset_was_on=0 status=0
    ascend_toolkit_env=$(ops_rec_toolkit_script) || return 0
    # A preconfigured runtime needs no setup script. An explicit path must work.
    [[ -n ${ASCEND_TOOLKIT_ENV:-} || -f ${ascend_toolkit_env} ]] || return 0
    # Toolkit scripts can expand variables a fresh shell has not set.
    [[ $- == *u* ]] && nounset_was_on=1
    set +u
    # shellcheck disable=SC1090
    source "${ascend_toolkit_env}" || status=$?
    if (( nounset_was_on )); then set -u; fi
    return "${status}"
}

# SOC_VERSION takes precedence over ACL. Isolate the toolkit's exports and
# shell options, and keep its output separate from the reported chip name.
detect_ops_rec_variant() {
    local variant
    normalize_ops_rec_variant "${SOC_VERSION:-}" && return 0
    command -v python3 >/dev/null 2>&1 || return 1
    variant="$(
        ops_rec_source_toolkit_env >&2 || exit 1
        python3 -c 'import acl; print(acl.get_soc_name())' 2>/dev/null
    )" || return 1
    normalize_ops_rec_variant "${variant}"
}

# --if-installed returns success when no installed package is found.
# --no-select only loads the environment: the installer, which verifies each
# family in a subprocess that names it, must not depend on a chip selection
# that needs the device a worker binds later.
load_ops_rec_env() {
    # Both adapter discovery and the wheel's env_setup.sh expand globs.
    # Run in the caller's shell for the exports, restoring its options even
    # when an incomplete wheel or the setup script causes an early return.
    local saved_flags="$-" result=0 had_failglob=0 had_dotglob=0
    local -a loaded_opp=()
    shopt -q failglob && had_failglob=1
    shopt -q dotglob && had_dotglob=1
    set +f
    _load_ops_rec_env "$@" || result=$?
    # Restoring GLOBIGNORE on function return can itself change dotglob.
    if (( had_dotglob )); then shopt -s dotglob; else shopt -u dotglob; fi
    if (( had_failglob )); then shopt -s failglob; else shopt -u failglob; fi
    if [[ ${saved_flags} == *f* ]]; then set -f; else set +f; fi
    if [[ ${saved_flags} == *e* ]]; then set -e; else set +e; fi
    # A failed selection must not leave the wrong wheel's paths ahead of
    # the current ones. No setup script means no change, even to an unset path.
    if (( result == 0 && ${#loaded_opp[@]} )); then
        export ASCEND_CUSTOM_OPP_PATH="${loaded_opp[0]}"
    fi
    return "${result}"
}

# The wheel prepends only missing entries. When switching back to a wheel
# or chip, put its existing paths first before CANN caches the vendor list.
_prioritize_ops_rec_family() {
    (( ${#loaded_opp[@]} )) || return 0
    local root paths entry selected="" other=""
    root=$(CDPATH='' cd -- "$1" && pwd) || return 1
    root="${root}/opp/$2"
    # Append a delimiter so trailing empty entries also survive the split.
    paths="${loaded_opp[0]}:"
    while [[ -n ${paths} ]]; do
        entry="${paths%%:*}"
        paths="${paths#*:}"
        case "${entry}" in
            "${root}"|"${root}/"*) selected+="${entry}:" ;;
            *) other+="${entry}:" ;;
        esac
    done
    paths="${selected}${other}"
    loaded_opp=("${paths%:}")
}

_load_ops_rec_env() {
    local GLOBIGNORE=''
    shopt -u failglob dotglob
    local if_installed=0 select=1
    local arg
    for arg in "$@"; do
        [[ $arg == --if-installed ]] && if_installed=1
        [[ $arg == --no-select ]] && select=0
    done
    local package_dir
    package_dir=$(ops_rec_package_dir) || package_dir=""
    local env_file="${package_dir}/env_setup.sh"
    local adapter family
    local -a candidates=()
    # Check every adapter even when the installer defers chip selection.
    # Every adapter must come with its operator directory, whichever family
    # is selected: the loader keeps the vendor paths it already has when the
    # directory of the selected family is missing, and would serve the
    # operators of another chip.
    for adapter in "${package_dir}"/ops_rec_atlas_*.so; do
        [[ -n ${package_dir} && -f ${adapter} ]] || continue
        family="atlas_${adapter##*/ops_rec_atlas_}"
        family="${family%.so}"
        ops_rec_family_is_complete "${package_dir}" "${family}" || return 1
        candidates+=("${family}")
    done
    # Custom builds may register the operators from one Python module or
    # a package, with or without an environment script. Adapter wheels must
    # still provide the complete vendor layout and setup script.
    local families="" python_only=0
    if (( ${#candidates[@]} == 0 )) && [[ -n ${package_dir} &&
        ( -f ${package_dir}/ops_rec.py || -f ${package_dir}/__init__.py ) ]]; then
        python_only=1
    fi
    if (( select )) && [[ -n ${package_dir} && -n ${OPS_REC_SOCS:-} ]]; then
        require_ops_rec_socs_request || return 1
        if ! families="$(normalize_ops_rec_variants "${OPS_REC_SOCS}")"; then
            printf "OPS_REC_SOCS='%s' names no chip variant; use atlas_a2, atlas_a3 or atlas_950\n" "${OPS_REC_SOCS}" >&2
            return 1
        fi
    fi
    if [[ -n ${package_dir} && -f ${env_file} ]]; then
        echo "Loading ops-rec environment from $env_file" >&2
        local workdir="$PWD" status=0
        # The wheel reads the variable under set -u. Keep its changes local
        # until both the setup script and the chip selection have succeeded.
        local -x ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:-}"
        # shellcheck disable=SC1090
        source "$env_file" || status=$?
        cd -- "$workdir" || return 1
        (( status == 0 )) || return "${status}"
        loaded_opp=("$ASCEND_CUSTOM_OPP_PATH")
    elif (( ! python_only )); then
        if (( if_installed && ${#candidates[@]} == 0 )); then
            return 0
        fi
        echo "Cannot find env_setup.sh of an installed ops-rec package" >&2
        return 1
    fi
    # GR imports ops-rec before a worker binds a device, so the loader cannot
    # detect the chip for that first import and falls back to its default
    # family. Select the family here, where the package is known: the only
    # adapter of a single-chip wheel, or, for a wheel with several adapters,
    # the families that OPS_REC_SOCS requests and otherwise the chip itself,
    # detected in the loader's order. The loader would otherwise default to
    # atlas_950, which a worker bound to another chip rejects; when neither
    # source names a family the wheel holds, the request is ambiguous and the
    # caller has to set OPS_REC_SOCS. The caller's choice stands.
    #
    # OPS_REC_FORCE_BUILD_VER is both the loader's input and this function's
    # output. OPS_REC_AUTO_BUILD_VER records the value that a previous call of
    # this function selected, so that a later call in the same shell can tell
    # that selection, which it recomputes from the current request, from an
    # override the caller exported itself, which it validates and keeps.
    if (( select )); then
        local forced="${OPS_REC_FORCE_BUILD_VER:-}"
        if [[ -n ${forced} && ${forced} != "${OPS_REC_AUTO_BUILD_VER:-}" ]]; then
            if ! family="$(normalize_ops_rec_variant "${forced}")"; then
                printf "OPS_REC_FORCE_BUILD_VER='%s' names no chip variant; use atlas_a2, atlas_a3 or atlas_950\n" "${forced}" >&2
                return 1
            fi
            if (( python_only )); then
                # A custom module need not implement the wheel's aliases.
                OPS_REC_FORCE_BUILD_VER="${family}"
            elif [[ ! -f ${package_dir}/ops_rec_${family}.so ]]; then
                printf 'OPS_REC_FORCE_BUILD_VER=%s selects %s, but the ops-rec wheel in %s holds no adapter for it; it holds an adapter for the chip families named by its ops_rec_atlas_*.so files.\n' "${forced}" "${family}" "${package_dir}" >&2
                return 1
            fi
            _prioritize_ops_rec_family "${package_dir}" "${family}" || return 1
            # Switching back to the old automatic family later is now an
            # explicit override too, even if its spelling is identical.
            export OPS_REC_FORCE_BUILD_VER
            unset OPS_REC_AUTO_BUILD_VER
            return 0
        fi
        local variant=""
        if [[ -n ${families} ]]; then
            # An explicit request limits the choice to the families it names,
            # for a wheel with one adapter as for one with several. Aliases and
            # repeats name a family once, as they do for the installer, and an
            # item that names no family is an error rather than dropped.
            local -a requested=()
            IFS=',' read -r -a requested <<< "${families}"
            candidates=()
            for family in "${requested[@]}"; do
                if (( python_only )) || [[ -f ${package_dir}/ops_rec_${family}.so ]]; then
                    candidates+=("${family}")
                fi
            done
            if (( ${#candidates[@]} == 0 )); then
                printf 'The ops-rec wheel in %s holds no adapter for %s. Export OPS_REC_SOCS with a chip family the wheel was built for, or rebuild it with that family.\n' "${package_dir}" "${families}" >&2
                return 1
            fi
        fi
        if (( python_only && ${#candidates[@]} == 0 )); then
            # With no request or detectable chip the custom module selects
            # its own default, as it did during the installer's probe.
            family="$(detect_ops_rec_variant)" || family=""
            variant="${family#atlas_}"
        elif (( ${#candidates[@]} == 1 )); then
            variant="${candidates[0]#atlas_}"
        elif (( ${#candidates[@]} > 1 )); then
            # More than one family remains: the chip picks among them.
            variant="$(detect_ops_rec_variant)" || variant=""
            local names=""
            for family in "${candidates[@]}"; do
                names="${names:+${names},}${family}"
            done
            if [[ -z ${variant} || ",${names}," != *",${variant},"* ]]; then
                printf 'Cannot select the chip variant of the ops-rec wheel in %s: the chip could not be detected, or the wheel and the request name no adapter for it. Export OPS_REC_SOCS with one of %s before loading the environment.\n' "${package_dir}" "${names}" >&2
                return 1
            fi
            variant="${variant#atlas_}"
        fi
        # atlas_<family> is the loader's own name for the family.
        if [[ -n ${variant} ]]; then
            _prioritize_ops_rec_family "${package_dir}" "atlas_${variant}" || return 1
            export OPS_REC_FORCE_BUILD_VER="atlas_${variant}"
            export OPS_REC_AUTO_BUILD_VER="atlas_${variant}"
        elif [[ -n ${forced} ]]; then
            # The previous selection was automatic and names no adapter now.
            unset OPS_REC_FORCE_BUILD_VER OPS_REC_AUTO_BUILD_VER
        fi
    fi
}

# Print a login-shell snippet for the installed wheel. The wheel's
# env_setup.sh enables errexit, so profiles must not source it; record the
# operator paths it exports and keep only the assignments.
ops_rec_profile_snippet() {
    local package_dir
    package_dir=$(ops_rec_package_dir) || return 1
    local env_file="${package_dir}/env_setup.sh"
    [[ -f ${env_file} ]] || return 1
    local baked
    baked=$(
        set +f
        unset GLOBIGNORE
        shopt -u failglob dotglob
        # Start from an empty path so that the result holds only the entries
        # of this wheel; the snippet adds them to any existing value.
        export ASCEND_CUSTOM_OPP_PATH=""
        # shellcheck disable=SC1090
        source "${env_file}" || exit 1
        printf '%s' "${ASCEND_CUSTOM_OPP_PATH:-}"
    ) || return 1
    [[ -n ${baked} ]] || return 1
    local -a entries=()
    IFS=':' read -r -a entries <<< "${baked}"
    printf '%s\n' \
        '# Generated by vLLM-GR from the installed ops-rec wheel; do not edit.' \
        '# A login shell exports these operator paths instead of sourcing' \
        '# env_setup.sh, which would enable errexit in that shell.'
    # load_ops_rec_env puts the selected family first. Respect that selection
    # in a child login shell, but do not let an obsolete path hide the image.
    # Keep the temporary variables inside a subshell and the snippet POSIX.
    printf 'if ! (\n    image=%q\n' ":${baked}:"
    cat <<'SH'
    paths=${ASCEND_CUSTOM_OPP_PATH:-}:
    while [ -n "$paths" ]; do
        entry=${paths%%:*}
        paths=${paths#*:}
        root=${entry%/vendors/*}
        case "$image" in *":$root:"*) break ;; esac
        case "$root" in
            */ops_rec/opp/atlas_a2|*/ops_rec/opp/atlas_a3|*/ops_rec/opp/atlas_950)
                [ -d "$entry" ] && [ -d "$root/vendors" ] &&
                    [ -f "$root/../../ops_rec_${root##*/}.so" ] && exit 0 ;;
        esac
    done
    exit 1
); then
SH
    local entry quoted pattern assignment
    local -i index
    # env_setup.sh prepends every directory it visits, so its last entry comes
    # first; prepending in reverse visiting order reproduces that result.
    # The emitted lines expand ASCEND_CUSTOM_OPP_PATH in the login shell, so
    # the single-quoted templates must stay unexpanded here.
    # shellcheck disable=SC2016
    for ((index = ${#entries[@]} - 1; index >= 0; index--)); do
        entry="${entries[index]}"
        [[ -n ${entry} ]] || continue
        quoted=$(printf '%q' "${entry}")
        # %q already escapes pattern characters and spaces for the shell.
        printf -v pattern '    *:%s:*) ;;' "${quoted}"
        printf -v assignment \
            '    *) export ASCEND_CUSTOM_OPP_PATH=%s"${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}" ;;' \
            "${quoted}"
        printf '%s\n' \
            'case ":${ASCEND_CUSTOM_OPP_PATH:-}:" in' "${pattern}" "${assignment}" 'esac'
    done
    printf '%s\n' 'fi'
}

# Give non-login Python processes the same defaults as the login profile.
# At image build time the profile has been loaded with an empty initial path.
ops_rec_write_image_pth() {
    python3 - "${1:?usage: ops_rec_write_image_pth SITE_PACKAGES}" <<'PY'
import os
import sys
from pathlib import Path

wheel = tuple(path for path in os.environ["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep) if path)
if not wheel:
    sys.exit("No ops-rec paths to record in the image")
code = f"""\
import os
wheel = {wheel!r}
current = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
entries = current.split(os.pathsep)
use_image = True
for entry in entries:
    root = entry.rsplit("/vendors/", 1)[0]
    if root in wheel:
        break
    if root.endswith(("/ops_rec/opp/atlas_a2", "/ops_rec/opp/atlas_a3", "/ops_rec/opp/atlas_950")):
        adapter = root + "/../../ops_rec_" + os.path.basename(root) + ".so"
        if os.path.isdir(entry) and os.path.isdir(root + "/vendors") and os.path.isfile(adapter):
            use_image = False
            break
if use_image:
    missing = [entry for entry in wheel if entry not in entries]
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(missing + ([current] if current else []))
"""
# site executes only single lines beginning with "import".
pth = Path(sys.argv[1]) / "ops_rec_env.pth"
pth.write_text("import os; exec(" + repr(code) + ", {})\n", encoding="utf-8")
PY
}

# The provenance marker sits next to env_setup.sh inside the installed package
# and names the source revision and the chip variants that built the wheel.
# pip removes only the files that the wheel's RECORD lists, so a reinstall of
# the same version leaves the marker in place. The marker therefore also
# carries a digest of the installed package, and it vouches for the files
# beside it only as long as that digest can be reproduced.
ops_rec_payload_digest() {
    local package_dir="$1"
    command -v python3 >/dev/null 2>&1 || return 1
    python3 - "${package_dir}" <<'PY'
# vllm-gr: digest the files that the ops-rec wheel installed
import hashlib
import os
import sys

package_dir = sys.argv[1]
# The wheel installs a package directory. A single module ops_rec.py is hashed
# on its own so that the modules installed next to it stay outside the digest.
module = os.path.join(package_dir, "ops_rec.py")
if os.path.islink(package_dir):
    sys.exit(f"Cannot verify linked package directory: {package_dir}")
if os.path.isfile(module) and not os.path.isfile(os.path.join(package_dir, "__init__.py")):
    files = [module]
else:
    files = []
    def fail_on_error(error):
        raise error

    for root, dirs, names in os.walk(package_dir, onerror=fail_on_error):
        # Python can import plugins through directory links that os.walk skips.
        for name in dirs:
            directory = os.path.join(root, name)
            if os.path.islink(directory):
                sys.exit(f"Cannot verify linked package directory: {directory}")
        # Ignore generated caches only. A standalone .pyc can be imported
        # without its source and is part of the installed payload.
        dirs[:] = sorted(name for name in dirs if name != "__pycache__")
        files += [
            os.path.join(root, name)
            for name in sorted(names)
            if root != package_dir or name not in (".vllm-gr-build.json", ".vllm-gr-build.json.tmp")
        ]
digest = hashlib.sha256()
for path in sorted(files):
    digest.update(os.path.relpath(path, package_dir).encode("utf-8"))
    digest.update(b"\0")
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
print(digest.hexdigest())
PY
}

ops_rec_stamp_build() {
    local package_dir="$1" revision="$2" socs="${3:-}"
    [[ -d ${package_dir} ]] || return 1
    local digest
    digest=$(ops_rec_payload_digest "${package_dir}") || return 1
    python3 - "${package_dir}" "${revision}" "${socs}" "${digest}" <<'PY'
# vllm-gr: record the ops-rec build provenance
import json
import os
import sys

package_dir, revision, socs, digest = sys.argv[1:5]
marker = {
    "source_revision": revision,
    "socs": socs or None,
    "ops": "all",
    "payload_sha256": digest,
}
target = os.path.join(package_dir, ".vllm-gr-build.json")
with open(target + ".tmp", "w", encoding="utf-8") as handle:
    json.dump(marker, handle, indent=2, sort_keys=True)
    handle.write("\n")
os.replace(target + ".tmp", target)
PY
}

# Succeed only when the installed package carries a marker for this revision
# whose wheel covers the requested chip variants. An empty SOCS request means
# every variant, which only a wheel built without --socs provides. The
# marker must also carry the digest of the package as it is installed now.
# Returns 0 when the wheel can be reused, 1 when it was built from another
# revision or for other variants, and 2 when the installed files differ from
# the ones the marker was written for, which includes markers written before
# digests were recorded.
ops_rec_stamp_matches() {
    local package_dir="$1" revision="$2" socs="${3:-}"
    local marker="${package_dir}/.vllm-gr-build.json"
    [[ -f ${marker} ]] || return 1
    local digest
    digest=$(ops_rec_payload_digest "${package_dir}") || return 1
    python3 - "${marker}" "${revision}" "${socs}" "${digest}" <<'PY'
# vllm-gr: compare the ops-rec build provenance
import json
import sys

marker, revision, socs, digest = sys.argv[1:5]
try:
    with open(marker, encoding="utf-8") as handle:
        record = json.load(handle)
except (OSError, ValueError):
    record = None
built = record.get("source_revision") if isinstance(record, dict) else None
built_socs = record.get("socs") if isinstance(record, dict) else None
# Entries are compared trimmed and lower-cased, so a marker written with a
# space after a comma still matches the canonical request.
requested = {name.strip().lower() for name in socs.split(",") if name.strip()}
if isinstance(built_socs, str) and built_socs:
    # The wheel holds exactly the variants it was built for.
    built_variants = {name.strip().lower() for name in built_socs.split(",") if name.strip()}
    covers = bool(requested) and requested <= built_variants
else:
    # Only a wheel built without --socs holds every variant.
    covers = built_socs is None
if built != revision or not covers:
    raise SystemExit(1)
raise SystemExit(0 if isinstance(record, dict) and record.get("payload_sha256") == digest else 2)
PY
}

# Remove the marker so that it stops vouching for the installed files.
ops_rec_forget_build() {
    local package_dir="$1"
    rm -f -- "${package_dir}/.vllm-gr-build.json" "${package_dir}/.vllm-gr-build.json.tmp"
}

# Print the directory that pip itself would install a non-pure wheel into.
# --target makes pip skip the fallback to the user site, so apply it here: the
# platform directory when it can be written to, otherwise the user site. A
# directory that does not exist yet is created inside its nearest existing
# ancestor, whose permission decides. Fails when neither can be written, so
# that the installer stops before it removes the installed wheel.
# Test callers pass alternate site paths and a user-site policy.
# shellcheck disable=SC2120
ops_rec_install_target() {
    python3 - "$@" <<'PY'
# vllm-gr: locate where pip installs a non-pure wheel
import os
import site
import sys
import sysconfig


def writable(path: str) -> bool:
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            return False
        path = parent
    # pip creates the package directories inside the target, so the
    # directory must allow writing and traversal.
    return os.path.isdir(path) and os.access(path, os.W_OK | os.X_OK)


platlib = sys.argv[1] if len(sys.argv) > 1 else sysconfig.get_path("platlib")
user_site = sys.argv[2] if len(sys.argv) > 2 else site.getusersitepackages()
if writable(platlib):
    print(platlib)
else:
    # ``python3 -S`` leaves the flag at None; read the interpreter's policy
    # for that case only, so that -s and PYTHONNOUSERSITE keep their effect.
    user_site_enabled = site.ENABLE_USER_SITE
    if user_site_enabled is None:
        user_site_enabled = site.check_enableusersite()
    if not user_site_enabled:
        sys.exit(f"{platlib} cannot be written to and the user site is disabled for this interpreter; run the installer with write access to {platlib}")
    if writable(user_site):
        print(user_site)
    else:
        sys.exit(f"neither {platlib} nor {user_site} can be written to; run the installer with write access to one of them")
PY
}

# Install a wheel that ops-rec's build.sh produced on this host.
#
# ops-rec's scripts/platform_tag.py rounds the glibc requirement it finds in the
# binaries up to the next manylinux policy release. A host whose glibc is not
# itself a policy release (openEuler 24.03 ships 2.38) therefore gets a wheel
# tagged for a newer glibc than the one that built it, and pip rejects that
# wheel on exactly the hosts able to run it. Passing the wheel's own platform
# tag skips the comparison; the caller's import probe is what proves that the
# wheel loads.
#
# The new wheel is unpacked into a staging directory inside the target and
# compared with the wheel before the installed wheel is touched. The installed
# wheel is then copied aside. Keep that copy until the installed files match
# the wheel and the optional verification function accepts the installation.
ops_rec_install_wheel() (
    # Staging, backup and rollback all enumerate files with globs.
    set +f
    unset GLOBIGNORE
    shopt -u failglob dotglob
    local wheel="${1:?usage: ops_rec_install_wheel WHEEL [VERIFY]}" verify="${2:-}"
    local target
    target=$(ops_rec_install_target) || return 1
    mkdir -p -- "${target}" || return 1
    # Lock the directory itself so two writers cannot replace each other's
    # backup. The subshell owns fd 9 through verification, stamping and the
    # EXIT trap. Closing the descriptor releases the lock even on failure.
    exec 9<"${target}" || return 1
    python3 -S - "${target}" <<'PY' || return 1
import fcntl
import sys

try:
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(f"Cannot update {sys.argv[1]}: another ops-rec installation is in progress")
PY
    local stage previous stale="" keep_previous="" rollback=0
    stage=$(mktemp -d "${target}/.ops-rec-stage.XXXXXX") || return 1
    previous=$(mktemp -d "${target}/.ops-rec-previous.XXXXXX") || {
        rm -rf -- "${stage}"
        return 1
    }
    # Called by the EXIT trap.
    # shellcheck disable=SC2329
    cleanup() {
        if (( rollback )); then
            restore || keep_previous="${previous}"
        fi
        rm -rf -- "${stage}"
        [[ -z ${stale} ]] || rm -rf -- "${stale}"
        [[ -n ${keep_previous} ]] || rm -rf -- "${previous}"
    }
    trap cleanup EXIT

    # pip reads requirement lists for uninstall as well as install. Keep
    # explicit constraints, but never let config or the environment add
    # packages to either command. These settings are local to this subshell.
    export PIP_CONFIG_FILE=/dev/null
    # PIP_PYTHON would direct uninstall to another interpreter without a backup.
    unset PIP_REQUIREMENT PIP_EDITABLE PIP_GROUP PIP_PYTHON
    local platform="${wheel##*-}"
    platform="${platform%.whl}"
    # --platform is only accepted together with --no-deps/--only-binary=:all:
    # and a target directory. --no-user keeps a user-install default of the
    # host from rejecting the target, which names the destination already.
    # An external bytecode cache would put pip's temporary target paths in
    # RECORD, outside the files we can back up on the next upgrade.
    if ! PYTHONPYCACHEPREFIX='' python3 -m pip install --force-reinstall --no-deps --only-binary=:all: \
        --platform "${platform}" --no-user --target "${stage}" "${wheel}"; then
        printf '[ops-rec] ERROR: could not install %s into %s; see the pip message above. The installed ops-rec package is unchanged.\n' \
            "${wheel}" "${target}" >&2
        return 1
    fi
    # Only move the staged package and its own metadata. Reject other
    # distributions before uninstall, while the target is still untouched.
    local entry version="${wheel##*/}"
    version="${version#ops_rec-}"
    version="${version%%-*}"
    local -a entries=()
    for entry in "${stage}"/* "${stage}"/.[!.]* "${stage}"/..?*; do
        [[ -e ${entry} || -L ${entry} ]] || continue
        case "${entry##*/}" in
            ops_rec|ops_rec.py|"ops_rec-${version}.dist-info") entries+=("${entry}") ;;
            __pycache__) continue ;;  # Never move a shared cache into site-packages.
            *)
                printf '[ops-rec] ERROR: unexpected staged entry %s; installation unchanged\n' "${entry}" >&2
                return 1
                ;;
        esac
    done
    # The package is a directory, or a module whose directory is passed.
    local staged="${stage}"
    [[ -d ${stage}/ops_rec ]] && staged="${stage}/ops_rec"
    if [[ ${staged} == "${stage}" && ! -f ${stage}/ops_rec.py ]]; then
        printf '[ops-rec] ERROR: %s installs no ops_rec package; the installed ops-rec package is unchanged.\n' "${wheel}" >&2
        return 1
    fi
    if ! ops_rec_wheel_matches_package "${wheel}" "${staged}"; then
        printf '[ops-rec] ERROR: the unpacked %s does not match the wheel; the installed ops-rec package is unchanged.\n' "${wheel}" >&2
        return 1
    fi
    # pip removes the distribution that owns the import. Anything else on
    # sys.path that holds ops_rec would then be imported in its place, so
    # refuse before anything changes.
    if ! ops_rec_shadowed_after_removal "${target}"; then
        return 1
    fi

    local package_dir="" digest="" had_marker="" path record
    package_dir=$(ops_rec_package_dir) || package_dir=""
    record=$(ops_rec_check_backup_scope "${package_dir}" "${target}" "${stage}/.uninstall-record") || return 1
    # OPS_REC_PKG_DIR may name the future package on a first install.
    # Clear only the old-package state, preserving the override for verification.
    if [[ -n ${package_dir} && ! -e ${package_dir} && ! -L ${package_dir} ]]; then
        package_dir=""
    fi
    if [[ -n ${package_dir} ]]; then
        digest=$(ops_rec_payload_digest "${package_dir}") || return 1
        # Timestamp-based pycs compare only whole seconds and source size.
        # External caches and a standalone module's shared __pycache__ can
        # outlive the old wheel. Advance staged sources even on rapid upgrades.
        python3 -S - "${stage}" "${target}" <<'PY' || return 1
import os
import sys
from pathlib import Path

stage, target = map(Path, sys.argv[1:])
for source in (stage / "ops_rec.py", *(stage / "ops_rec").rglob("*.py")):
    previous = target / source.relative_to(stage)
    if not source.is_file() or not previous.is_file():
        continue
    current = source.stat()
    old_second = int(previous.stat().st_mtime)
    if int(current.st_mtime) <= old_second:
        os.utime(source, (current.st_atime, old_second + 1))
PY
        [[ -f ${package_dir}/.vllm-gr-build.json ]] && had_marker=1
        # A single-file module reports the site directory as package_dir.
        # Never copy all of site-packages into its own backup directory.
        if [[ -n ${had_marker} && ${package_dir} -ef ${target} ]]; then
            cp -a -- "${package_dir}/.vllm-gr-build.json" "${previous}/" || return 1
        fi
    fi
    for path in "${target}/ops_rec" "${target}/ops_rec.py" "${target}"/ops_rec-*.dist-info; do
        [[ -e ${path} || -L ${path} ]] || continue
        cp -a -- "${path}" "${previous}/" || return 1
    done

    # Called by cleanup on rollback.
    # shellcheck disable=SC2329
    restore() {
        local path restored="" status=0
        for path in "${target}/ops_rec" "${target}/ops_rec.py" "${target}"/ops_rec-*.dist-info; do
            [[ -e ${path} || -L ${path} ]] || continue
            rm -rf -- "${path}" || status=1
        done
        for path in "${previous}"/* "${previous}/.vllm-gr-build.json"; do
            [[ -e ${path} || -L ${path} ]] || continue
            cp -a -- "${path}" "${target}/" || status=1
        done
        if [[ -n ${package_dir} ]]; then
            restored=$(ops_rec_package_dir) || restored=""
            [[ ${restored} && $(ops_rec_realpath "${restored}") == "$(ops_rec_realpath "${package_dir}")" ]] || status=1
            [[ -n ${digest} && $(ops_rec_payload_digest "${package_dir}") == "${digest}" ]] || status=1
            [[ -z ${had_marker} || -f ${package_dir}/.vllm-gr-build.json ]] || status=1
        fi
        if (( status != 0 )); then
            printf '[ops-rec] ERROR: could not restore the previous ops-rec package into %s; its copy is kept in %s\n' \
                "${target}" "${previous}" >&2
            return 1
        fi
        printf '[ops-rec] Rolled back installation in %s\n' "${target}"
    }

    # Only mutate the installation after every backup succeeded. A marker
    # left in the package would look like a namespace package after uninstall.
    rollback=1
    if [[ -n ${package_dir} ]]; then
        ops_rec_forget_build "${package_dir}" ||
            { printf '[ops-rec] ERROR: could not remove the build marker in %s\n' "${package_dir}" >&2; return 1; }
    fi
    # The backup holds the original RECORD. Keep external caches out of
    # both the uninstall list and the paths pip infers from Python sources.
    if [[ -n ${record} ]]; then
        mv -- "${stage}/.uninstall-record" "${record}" || return 1
    fi
    # pip reports a failed uninstall, but the install that follows would still
    # exit successfully next to the old package, so the failure must stop here.
    if ! PYTHONPYCACHEPREFIX='' python3 -m pip uninstall --yes ops_rec >/dev/null; then
        printf '[ops-rec] ERROR: could not remove the installed ops_rec package; see the pip message above\n' >&2
        return 1
    fi
    local remnant
    # OPS_REC_PKG_DIR can still name the directory pip just removed.
    if remnant=$(ops_rec_package_dir) && [[ -d ${remnant} ]]; then
        if ! ops_rec_cache_only_remnant "${remnant}" "${target}"; then
            printf '[ops-rec] ERROR: the previous ops_rec package in %s is not a bytecode remnant inside %s; see the reason above\n' \
                "${remnant}" "${target}" >&2
            return 1
        fi
        # Only bytecode that pip did not install is left. Python would still
        # find the directory as a namespace package, and the import of the new
        # wheel would resolve to it, so move it aside until the wheel is in.
        stale="${remnant}.vllm-gr-stale.$$"
        mv -- "${remnant}" "${stale}" || return 1
    fi
    for entry in "${entries[@]}"; do
        mv -- "${entry}" "${target}/" || return 1
    done
    ops_rec_wheel_is_imported "${wheel}" || return 1
    if [[ -n ${verify} ]]; then
        # Probe fresh code without reading or populating the caller's cache
        # with a wheel we may still roll back.
        PYTHONPYCACHEPREFIX="${stage}/.probe-cache" "${verify}" || return 1
    fi
    rollback=0
    # Refresh only after committing the install. Rollback needs the old caches.
    if [[ -n ${PYTHONPYCACHEPREFIX:-} ]]; then
        ops_rec_refresh_external_cache "${target}" ||
            printf '[ops-rec] WARNING: could not refresh the ops-rec bytecode in %s\n' "${PYTHONPYCACHEPREFIX}" >&2
    fi
    printf '[ops-rec] Installed %s into %s\n' "${wheel}" "${target}"
)

# An unchecked hash pyc ignores the new source's mtime and content. Recompile
# stale entries for this interpreter without populating unrelated caches.
ops_rec_refresh_external_cache() {
    python3 -B - "$1" <<'PY'
import importlib.util
import os
import py_compile
import sys
from pathlib import Path

if not sys.pycache_prefix:
    sys.exit(0)
# PEP 552: hash-based bytecode with the check_source bit clear.
unchecked = importlib.util.MAGIC_NUMBER + b"\x01\x00\x00\x00"

def refresh(source):
    for level in (0, 1, 2):
        cache = Path(importlib.util.cache_from_source(str(source), optimization=level or ""))
        try:
            if not cache.is_file():
                continue
            with cache.open("rb") as handle:
                header = handle.read(16)
            if header[:8] == unchecked and header[8:] != importlib.util.source_hash(source.read_bytes()):
                py_compile.compile(
                    str(source), str(cache), doraise=True, optimize=level,
                    invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
                )
        except (OSError, py_compile.PyCompileError) as exc:
            print(f"[ops-rec] WARNING: could not refresh {cache}: {exc}", file=sys.stderr)

# Python mirrors the import path, including any symlink in PYTHONPATH.
target = os.path.realpath(sys.argv[1])
for site in {Path(sys.argv[1]), *map(Path, sys.path)}:
    if os.path.realpath(site) != target:
        continue
    for source in (site / "ops_rec.py", *(site / "ops_rec").rglob("*.py")):
        if source.is_file():
            refresh(source)
PY
}

ops_rec_realpath() {
    python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1"
}

# Fail when an entry of sys.path outside TARGET holds an importable ops_rec.
# Once pip removes the installed wheel from TARGET, Python would import that
# one instead of the wheel about to be installed.
ops_rec_shadowed_after_removal() {
    python3 - "$1" <<'PY'
# vllm-gr: find another ops_rec that the uninstall would expose
import importlib.machinery
import os
import sys

target = os.path.realpath(sys.argv[1])
for entry in sys.path:
    path = os.getcwd() if not entry else entry
    if not os.path.isdir(path):
        continue
    real = os.path.realpath(path)
    if real == target or real.startswith(target + os.sep):
        continue
    if importlib.machinery.PathFinder.find_spec("ops_rec", [path]) is not None:
        sys.exit(
            f"Python would import ops_rec from {path} once the installed wheel "
            f"in {target} is removed, so the new wheel would never be used. "
            "Remove that path from PYTHONPATH, or the directory, before "
            "installing."
        )
PY
}

# Succeed when DIR, inside TARGET, holds nothing but __pycache__ directories
# with bytecode: the remnant pip leaves behind after it uninstalled a package
# that Python had imported with -O. Such a directory has no importable code,
# yet Python finds it as a namespace package. A directory elsewhere on sys.path
# is not pip's remnant, and a bare .pyc next to a missing source still
# imports, so both are refused.
ops_rec_cache_only_remnant() {
    python3 - "$1" "$2" <<'PY'
# vllm-gr: tell a bytecode-only remnant from an installed package
import importlib.util
import os
import sys

root, target = (os.path.realpath(arg) for arg in sys.argv[1:3])
if root != target and not root.startswith(target + os.sep):
    sys.exit(f"{sys.argv[1]} is not inside the installation target {sys.argv[2]}")
spec = importlib.util.find_spec("ops_rec")
if spec is not None and spec.origin:
    sys.exit(f"Python still imports ops_rec from {spec.origin}")
for base, dirs, files in os.walk(root):
    if any(os.path.islink(os.path.join(base, name)) for name in dirs + files):
        sys.exit(f"{base} holds a symbolic link")
    if files and (base == root or os.path.basename(base) != "__pycache__"):
        sys.exit(f"{base} holds files outside a __pycache__ directory")
    if any(not name.endswith(".pyc") for name in files):
        sys.exit(f"{base} holds files that are not bytecode")
PY
}

# pip uninstalls files listed in RECORD even if the package no longer imports.
# Check the same scope as the backup loop before removing the old marker.
# If pip recorded external bytecode, stage a filtered copy for uninstall
# and print the backed-up RECORD path that it will temporarily replace.
ops_rec_check_backup_scope() {
    python3 - "$1" "$2" "$3" <<'PY'
import csv
import importlib.metadata
import io
import os
import re
import sys
from functools import cache
from pathlib import Path

target = Path(sys.argv[2]).resolve()
if sys.argv[1]:
    package_dir = Path(sys.argv[1]).resolve()
    single_module = package_dir == target and (target / "ops_rec.py").is_file()
    if not single_module and package_dir != target / "ops_rec":
        sys.exit(f"Cannot back up ops_rec from {package_dir} in the installation target {target}")
try:
    distribution = importlib.metadata.distribution("ops_rec")
except importlib.metadata.PackageNotFoundError:
    sys.exit(0)
root = Path(distribution.locate_file("")).absolute()
if root.resolve() != target:
    sys.exit(f"Cannot back up the ops-rec distribution in {root} from {target}")
record = distribution.read_text("RECORD")
if not record:
    sys.exit("Cannot verify the files pip would uninstall: ops-rec has no RECORD")
rows = [row for row in csv.reader(io.StringIO(record)) if row and row[0]]
# pip records the generated bytecode of a standalone ops_rec.py beside
# other modules' caches. It is regenerated from the backed-up source.
module_caches = {
    Path("__pycache__") / f"ops_rec.{sys.implementation.cache_tag}{suffix}.pyc"
    for suffix in ("", ".opt-1", ".opt-2")
}
has_module = (target / "ops_rec.py").is_file() and any(row[0] == "ops_rec.py" for row in rows)
# External caches must correspond to a recorded source and this interpreter.
cache_files = {
    source.with_suffix(f".{sys.implementation.cache_tag}{suffix}.pyc")
    for source in (Path(row[0]) for row in rows)
    if source.suffix == ".py" and ".." not in source.parts
    and (source == Path("ops_rec.py") or source.parts[0] == "ops_rec")
    for suffix in ("", ".opt-1", ".opt-2")
}

@cache
def mirrored_site(base):
    # pip --target compiles under a temporary home before moving the wheel.
    if base.name == "python" and base.parent.name in ("lib", "lib64"):
        return re.fullmatch(r"pip-target-[a-z0-9_]{8}", base.parent.parent.name) is not None
    # The old PYTHONPYCACHEPREFIX may be unset and the venv may have been
    # reached via a symlink. The mirrored source root must resolve to TARGET.
    return any(Path("/", *base.parts[i:]).resolve() == target for i in range(1, len(base.parts)))

def external_cache(path):
    path = Path(os.path.abspath(root / path))
    return any(path.relative_to(base) in cache_files and mirrored_site(base) for base in path.parents)

external = set()
for name, *metadata in rows:
    path = Path(name)
    if has_module and path in module_caches and metadata == ["", ""]:
        continue
    if path.parts and ".." not in path.parts:
        top = path.parts[0]
        if path == Path("ops_rec.py") or top == "ops_rec" or Path(top).match("ops_rec-*.dist-info"):
            continue
    if metadata == ["", ""] and external_cache(path):
        external.add(name)
        continue
    sys.exit(f"Cannot upgrade ops-rec: {path} in RECORD is outside the installation backup")
if external:
    records = list(target.glob("ops_rec-*.dist-info/RECORD"))
    if len(records) != 1 or records[0].parent.is_symlink() or records[0].read_text(encoding="utf-8") != record:
        sys.exit("Cannot identify a unique ops-rec RECORD inside the installation backup")
    with open(sys.argv[3], "x", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(row for row in rows if row[0] not in external)
    print(records[0])
PY
}

# Fail unless PACKAGE_DIR holds the ops_rec files of WHEEL, byte for byte.
# A wheel can be unpacked next to a package directory that survived its
# uninstall, and comparing the directory alone would then pass.
ops_rec_wheel_matches_package() {
    local wheel="${1:?usage: ops_rec_wheel_matches_package WHEEL PACKAGE_DIR}"
    local package_dir="${2:?usage: ops_rec_wheel_matches_package WHEEL PACKAGE_DIR}"
python3 - "${wheel}" "${package_dir}" <<'PY'
# vllm-gr: compare the imported ops_rec package with the wheel payload
import hashlib
import os
import sys
import zipfile

wheel, package_dir = sys.argv[1:3]
payload = []
with zipfile.ZipFile(wheel) as archive:
    for entry in archive.infolist():
        # An archive may list the package directories themselves; only files
        # are installed and compared.
        if entry.is_dir():
            continue
        # Only the package is imported; dist-info and companion directories
        # are not. The package is either a module or a directory.
        if entry.filename.startswith("ops_rec/"):
            path = os.path.join(package_dir, *entry.filename[len("ops_rec/"):].split("/"))
        elif entry.filename == "ops_rec.py":
            path = os.path.join(package_dir, entry.filename)
        else:
            continue
        if not os.path.isfile(path):
            sys.exit(f"the installed package is missing {entry.filename}")
        payload.append(entry.filename)
        with open(path, "rb") as installed:
            if hashlib.sha256(installed.read()).digest() != hashlib.sha256(archive.read(entry)).digest():
                sys.exit(f"the installed {entry.filename} differs from the wheel")
if not payload:
    sys.exit("the wheel holds no ops_rec package")
PY
}

# Fail unless Python resolves the ops_rec import to the files in WHEEL.
ops_rec_wheel_is_imported() {
    local wheel="${1:?usage: ops_rec_wheel_is_imported WHEEL}"
    local package_dir
    package_dir=$(ops_rec_package_dir) || package_dir=""
    if [[ -z "${package_dir}" ]]; then
        printf '[ops-rec] ERROR: Python cannot import ops_rec from %s\n' "${wheel}" >&2
        return 1
    fi
    if ! ops_rec_wheel_matches_package "${wheel}" "${package_dir}"; then
        printf '[ops-rec] ERROR: the installed ops_rec package does not match %s\n' "${wheel}" >&2
        return 1
    fi
}
