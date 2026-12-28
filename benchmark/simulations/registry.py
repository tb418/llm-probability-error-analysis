#!/usr/bin/env python3
"""Registry discovering all 73 MAST20004 simulators and exporting param_contracts.json."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from simulations.base import SimulatorSpec

SECTION_MODULES: dict[int, str] = {
    1: "simulations.sim_01_axioms",
    2: "simulations.sim_02_conditional_independence",
    3: "simulations.sim_03_random_variables",
    4: "simulations.sim_04_special_discrete",
    5: "simulations.sim_05_special_continuous",
    6: "simulations.sim_06_bivariate",
    7: "simulations.sim_07_generating_functions_limits",
    8: "simulations.sim_08_stochastic_processes",
}

EXPECTED_COUNTS: dict[int, int] = {
    1: 8,
    2: 9,
    3: 8,
    4: 9,
    5: 9,
    6: 12,
    7: 9,
    8: 9,
}

CONTRACTS_PATH = os.path.join(ROOT, "simulations", "param_contracts.json")


def load_section_specs(section: int) -> list[SimulatorSpec]:
    if section not in SECTION_MODULES:
        raise ValueError(f"Unknown section: {section}")
    mod = importlib.import_module(SECTION_MODULES[section])
    specs = getattr(mod, "SPECS", None)
    if not isinstance(specs, list):
        raise RuntimeError(f"{SECTION_MODULES[section]} must define SPECS: list[SimulatorSpec]")
    return specs


def load_all_specs() -> dict[str, SimulatorSpec]:
    registry: dict[str, SimulatorSpec] = {}
    for sec in sorted(SECTION_MODULES):
        for spec in load_section_specs(sec):
            if spec.gen_id in registry:
                raise RuntimeError(f"Duplicate gen_id registered: {spec.gen_id}")
            registry[spec.gen_id] = spec
    return registry


def export_param_contracts(out_path: str = CONTRACTS_PATH) -> dict[str, Any]:
    """Export strictly parameter schemas & metadata (ZERO simulation code or anchor values)."""
    registry = load_all_specs()
    contracts: dict[str, Any] = {
        "_note": (
            "Auto-exported parameter contracts for all 73 MAST20004 simulators. "
            "Contains ONLY JSON Schemas, canonical enum lists, and method flags — no simulation code."
        ),
        "total_families": len(registry),
        "families": {},
    }
    for gid in sorted(registry):
        spec = registry[gid]
        enums: dict[str, list[Any]] = {}
        props = spec.param_schema.get("properties", {})
        for k, v in props.items():
            if isinstance(v, dict) and "enum" in v:
                enums[k] = list(v["enum"])
        contracts["families"][gid] = {
            "gen_id": spec.gen_id,
            "section": spec.section,
            "title": spec.title,
            "verification_mode": spec.verification_mode,
            "method_flags": list(spec.method_flags),
            "enums": enums,
            "param_schema": spec.param_schema,
        }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(contracts, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return contracts


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect/export MAST20004 simulator registry.")
    parser.add_argument("--export-contracts", action="store_true", help="Write param_contracts.json")
    parser.add_argument("--out", default=CONTRACTS_PATH, help="Output path for param_contracts.json")
    args = parser.parse_args()

    if args.export_contracts:
        data = export_param_contracts(args.out)
        print(f"Exported {data['total_families']} family contracts to {args.out}")
    else:
        reg = load_all_specs()
        print(f"Loaded {len(reg)}/73 simulators.")


if __name__ == "__main__":
    main()
