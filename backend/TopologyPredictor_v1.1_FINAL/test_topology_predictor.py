from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from topology_predictor import TopologyPredictor
from topology_config_catalog import build_catalog

ROOT = Path(__file__).resolve().parent

MODEL1_EXAMPLE_N1 = {
    "user_request": "I want to predict future electricity demand from historical hourly measurements.",
    "predicted_workload": {"task": "time_series_forecasting", "parallelism": 1},
    "predicted_cluster": {
        "n": 1,
        "nodes": [{
            "node_id": "pi1", "model": "Raspberry Pi 3 Model B+", "node_type_id": "pi3bplus_1_eth",
            "generation": 3, "ram_gb": 1.0, "cpu": "Cortex-A53", "cpu_cores": 4, "cpu_ghz": 1.4,
            "network_type": "ethernet", "network_mbps": 300.0, "mu": 2459.22, "capacity": 262,
            "transfer_time": 1.526e-05, "effective_capacity": 2459.22, "role": "worker",
        }],
    },
    "load_balancer_input": {
        "mu": [2459.22], "n": 1, "lam": 1048.374, "transfer_time": [1.526e-05], "capacity": [262],
        "is_bursty": 0, "burst_factor": 1.0, "payload_per_work_unit_kb": 0.572315,
    },
}


def case_with_nodes(nodes: list[dict], lam: float = 250.0, ppu: float = 1.0, bursty: int = 0, burst_factor: float = 1.0) -> dict:
    return {
        "predicted_workload": {"task": "test", "parallelism": 1},
        "predicted_cluster": {"n": len(nodes), "nodes": nodes},
        "load_balancer_input": {
            "mu": [n["mu"] for n in nodes],
            "n": len(nodes), "lam": lam,
            "transfer_time": [n["transfer_time"] for n in nodes],
            "capacity": [n["capacity"] for n in nodes],
            "is_bursty": bursty, "burst_factor": burst_factor,
            "payload_per_work_unit_kb": ppu,
        },
    }


def assert_candidate_schema(item: dict) -> None:
    required = {
        "topology", "equivalent_topologies", "feasible", "simulated", "topology_cost",
        "mean_path_latency_ms", "p95_path_latency_ms", "resource_load_imbalance",
        "max_resource_utilization", "overload_fraction", "edge_count", "hop_count_mean", "notes",
    }
    missing = required - item.keys()
    assert not missing, f"candidate schema missing fields: {sorted(missing)}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model1-dir", type=Path, default=ROOT.parent / "Model1_v2.48_FINAL")
    args = parser.parse_args()

    dataset = args.model1_dir / "dataset_flat_v2.4_planner_baseline.csv"
    hardware = args.model1_dir / "hardware_catalog.json"
    if not dataset.exists() or not hardware.exists():
        raise FileNotFoundError(f"Model-1 reference files not found: {dataset} / {hardware}")

    predictor = TopologyPredictor(max_workers=5, parallel=True, executor="process")
    base = MODEL1_EXAMPLE_N1["predicted_cluster"]["nodes"][0]

    # n=1: no topology exists/required.
    r1 = predictor.predict(MODEL1_EXAMPLE_N1)
    assert r1["selected_topology"] == "none"
    assert r1["topology_required"] is False
    assert r1["candidate_results"] == []

    # n=2: dedicated point-to-point case; normalized candidate schema.
    node2 = {**base, "node_id": "pi2"}
    r2 = predictor.predict(case_with_nodes([base, node2]))
    assert r2["selected_topology"] == "point_to_point"
    assert r2["topology_graph"]["edges"] == [["pi1", "pi2"]]
    assert r2["candidate_simulation_count"] == 0
    assert r2["candidate_label_count"] == 1
    assert len(r2["candidate_results"]) == 1
    assert r2["candidate_results"][0]["topology"] == "point_to_point"
    assert_candidate_schema(r2["candidate_results"][0])

    # n=3: equivalent labels are reported, but selection is canonical and deterministic.
    n3 = [{**base, "node_id": f"pi{i}"} for i in range(1, 4)]
    r3 = predictor.predict(case_with_nodes(n3, lam=100.0, ppu=0.2))
    assert {x["topology"] for x in r3["candidate_results"]} == {"ring", "star", "bus", "mesh", "hybrid"}
    assert r3["candidate_simulation_count"] == 3
    assert r3["candidate_physical_graph_count"] == 3
    assert r3["selected_topology"] in {"ring", "star", "bus"}
    assert r3["selected_topology"] == r3["selected_topology_canonical"]
    assert r3["topology_graph"]["edges"]
    for item in r3["candidate_results"]:
        assert_candidate_schema(item)
        assert item["canonical_topology"] in {"ring", "star", "bus"}
        if item["topology"] in {"mesh", "hybrid"}:
            assert item["canonical_topology"] == "ring"
        if item["topology"] == "bus":
            assert item["canonical_topology"] == "bus"
        if item["topology"] == "star":
            assert item["canonical_topology"] == "star"

    # n>=4 heterogeneous: exact Model-1 nodes are retained.
    heterogeneous = [
        {**base, "node_id": "pi1", "network_mbps": 940.0, "mu": 10945.45, "effective_capacity": 10945.45,
         "model": "Raspberry Pi 5", "node_type_id": "pi5_8_eth", "ram_gb": 8.0},
        {**base, "node_id": "pi2", "network_mbps": 940.0, "mu": 10945.45, "effective_capacity": 10945.45,
         "model": "Raspberry Pi 5", "node_type_id": "pi5_8_eth", "ram_gb": 8.0},
        {**base, "node_id": "pi3", "network_mbps": 300.0, "mu": 2459.22, "effective_capacity": 2459.22,
         "model": "Raspberry Pi 3 Model B+", "node_type_id": "pi3bplus_1_eth", "ram_gb": 1.0},
        {**base, "node_id": "pi4", "network_mbps": 300.0, "mu": 2459.22, "effective_capacity": 2459.22,
         "model": "Raspberry Pi 3 Model B+", "node_type_id": "pi3bplus_1_eth", "ram_gb": 1.0},
    ]
    r4 = predictor.predict(case_with_nodes(heterogeneous, lam=50.0, ppu=0.1, bursty=1, burst_factor=2.0))
    assert len(r4["nodes"]) == 4
    assert r4["candidate_simulation_count"] == 5
    assert {x["topology"] for x in r4["candidate_results"]} == set(("ring", "star", "bus", "mesh", "hybrid"))

    # All 163 distinct Model-1 planner configurations.
    catalog = build_catalog(dataset, hardware)
    assert len(catalog) == 163, f"Expected 163 distinct Model-1 configurations, got {len(catalog)}"
    counts_by_n: dict[int, int] = {}
    t0 = time.perf_counter()
    all_results = []
    for c in catalog:
        counts_by_n[c["n"]] = counts_by_n.get(c["n"], 0) + 1
        inp = case_with_nodes(c["nodes"], lam=10.0, ppu=0.5)
        out = predictor.predict(inp)
        if c["n"] == 1:
            assert out["selected_topology"] == "none"
            assert out["candidate_results"] == []
        elif c["n"] == 2:
            assert out["selected_topology"] == "point_to_point"
            assert out["candidate_simulation_count"] == 0
            assert len(out["candidate_results"]) == 1
        else:
            assert out["topology_required"] is True
            assert out["candidate_simulation_count"] >= 1
            assert all(len(x["topology"]) > 0 for x in out["candidate_results"])
        all_results.append({
            "config_id": c["config_id"],
            "n": c["n"],
            "heterogeneous": c["heterogeneous"],
            "cluster_node_type_counts": c["cluster_node_type_counts"],
            "selected_topology": out["selected_topology"],
            "candidate_simulation_count": out.get("candidate_simulation_count", 0),
            "topology_required": out["topology_required"],
        })
    elapsed = time.perf_counter() - t0

    result_file = ROOT / "topology_predictor_all_163_results_v11.json"
    payload = {
        "catalog_size": len(catalog),
        "n_min": min(c["n"] for c in catalog),
        "n_max": max(c["n"] for c in catalog),
        "n1_count": counts_by_n.get(1, 0),
        "n2_count": counts_by_n.get(2, 0),
        "n_ge3_count": sum(v for k, v in counts_by_n.items() if k >= 3),
        "elapsed_seconds": elapsed,
        "results": all_results,
    }
    result_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("PASS: n=1 special case")
    print("PASS: n=2 point-to-point special case + normalized schema")
    print("PASS: n=3 canonical equivalence handling")
    print("PASS: n=4 heterogeneous configuration + five concurrent candidates")
    print(f"PASS: all {len(catalog)} distinct Model-1 cluster configurations fully analyzed")
    print(f"  n=1: {counts_by_n.get(1,0)} configs")
    print(f"  n=2: {counts_by_n.get(2,0)} configs")
    print(f"  n>=3: {sum(v for k,v in counts_by_n.items() if k>=3)} configs")
    print(f"  elapsed: {elapsed:.3f} s")
    print(f"  results: {result_file}")


if __name__ == "__main__":
    main()
