"""Enumerate the distinct Pi cluster configurations produced by Model 1."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class NodeSpec:
    node_type_id: str
    model: str
    generation: int
    ram_gb: float
    cpu: str
    cpu_cores: int
    cpu_ghz: float
    network_type: str
    network_mbps: float
    mu: float
    capacity: int
    transfer_time: float
    effective_capacity: float


def load_hardware_catalog(path: str | Path) -> dict[str, dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {x["node_type_id"]: x for x in data["hardware"]}


def distinct_cluster_counts(dataset_csv: str | Path) -> list[dict[str, int]]:
    df = pd.read_csv(dataset_csv, usecols=["cluster_node_type_counts", "n"])
    seen: dict[str, dict[str, int]] = {}
    for _, row in df.iterrows():
        raw = json.loads(row["cluster_node_type_counts"])
        canonical = {k: int(v) for k, v in sorted(raw.items()) if int(v) > 0}
        key = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
        seen[key] = canonical
    return list(seen.values())


def make_nodes(cluster_counts: dict[str, int], hardware: dict[str, dict[str, Any]], ppu_kb: float = 1.0) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    idx = 1
    for node_type_id, count in sorted(cluster_counts.items()):
        h = hardware[node_type_id]
        bw = float(h["network_mbps"])
        mu = float(h["mu_model"])
        transfer_s = (ppu_kb * 8.0) / (bw * 1000.0)
        effective = min(mu, 1.0 / transfer_s) if transfer_s > 0 else mu
        capacity = max(2, int(float(h["ram_gb"]) * 1024 * 0.05 / (200 / 1024)))
        for _ in range(int(count)):
            nodes.append({
                "node_id": f"pi{idx}",
                "node_type_id": node_type_id,
                "model": h["model"],
                "generation": int(h["generation"]),
                "ram_gb": float(h["ram_gb"]),
                "cpu": h["cpu"],
                "cpu_cores": int(h["cores"]),
                "cpu_ghz": float(h["ghz"]),
                "network_type": h["network_type"],
                "network_mbps": bw,
                "mu": mu,
                "capacity": capacity,
                "transfer_time": transfer_s,
                "effective_capacity": effective,
            })
            idx += 1
    return nodes


def build_catalog(dataset_csv: str | Path, hardware_catalog_json: str | Path) -> list[dict[str, Any]]:
    hardware = load_hardware_catalog(hardware_catalog_json)
    configs = distinct_cluster_counts(dataset_csv)
    out: list[dict[str, Any]] = []
    for i, counts in enumerate(configs, start=1):
        n = sum(counts.values())
        out.append({
            "config_id": f"M1CFG-{i:03d}",
            "n": n,
            "heterogeneous": len(counts) > 1,
            "cluster_node_type_counts": counts,
            "nodes": make_nodes(counts, hardware),
        })
    return out
