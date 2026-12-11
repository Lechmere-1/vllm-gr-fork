# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Complete GPU dashboard workloads, in beam:input:batch order."""

# All scenarios displayed for GPU V2 by the dashboard at 4c32a8af.
# The published page rebuilds runs/; daily_runner.sh defaults cover only a subset.
DEFAULT_SCENARIO_SPECS = tuple(
    f"{beam}:{length}:{batch}"
    for batch in (1, 2, 4)
    for beam in (128, 256)
    for length in (128, 512, 1024, 5120, 10240)
) + (
    "64:1024:1",
    "128:2048:1",
    "128:4096:1",
    "1024:4096:4:customer",
)


def parse_scenario_spec(spec: str) -> dict[str, int | bool]:
    if spec not in DEFAULT_SCENARIO_SPECS:
        raise ValueError(f"unsupported GPU dashboard scenario: {spec!r}")
    fields = spec.split(":")
    return {
        "beam": int(fields[0]),
        "input": int(fields[1]),
        "batch": int(fields[2]),
        "customer": len(fields) == 4,
    }


def scenario_slug(spec: str) -> str:
    row = parse_scenario_spec(spec)
    suffix = "-customer" if row["customer"] else ""
    return f"b{row['batch']}-bw{row['beam']}-in{row['input']}{suffix}-mr-v2"
