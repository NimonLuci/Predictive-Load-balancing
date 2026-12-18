# Topology Predictor v1.1 Final

Standalone topology analysis component for the planned:

`Model 1 v2.48 -> Topology Predictor/Selector -> Model 2 v2.3`

## Runtime behavior

- `n = 1`: returns `selected_topology = "none"`; no topology simulation.
- `n = 2`: returns `selected_topology = "point_to_point"`; no five-way simulation because the named families collapse to the same simple two-node graph. Output uses the same normalized candidate metric schema used for simulated cases.
- `n >= 3`: constructs Ring, Star, Bus, Mesh, and the defined Hybrid graph around the exact Model-1 nodes. Physically equivalent graph families are simulated once and reported under their aliases. Candidate simulations are submitted concurrently using `ProcessPoolExecutor` by default (up to five workers).

## Exact heterogeneous handling

Topology construction uses the actual Model-1 node records, including node type, effective capacity, RAM, and network bandwidth. The graph builder is deterministic so the same Model-1 output produces the same topology graph.

## Small-n canonicalization

For `n=3`, the five labels are not five distinct simple graphs under the definitions used here:

- Star and Bus are the same 3-node path.
- Ring, Mesh, and Hybrid are the same 3-node triangle under the Hybrid definition.

These equivalent labels are still reported, but selection occurs once per physical graph and uses a fixed canonical label to avoid arbitrary alias selection.

## Topology evaluation baseline

The selector currently uses a standalone network-level topology suitability simulator. It uses Model-1 arrival/load values, burst factor, payload-per-work-unit, parallelism, and each node's bandwidth. The objective is:

`1.0 * mean_path_latency + 0.5 * p95_path_latency + 2.0 * resource_load_imbalance + 5.0 * overload_fraction`

This is intentionally a **topology-analysis baseline** at this stage. Model 2 has not yet been modified to include topology, so this component does not claim that its present network simulator is already the final topology-aware Model-2 simulator. The next stage is to modify Model 2's simulator and training data so its ground truth directly includes the selected topology.

## Model-1 input contract

The predictor consumes the complete Model-1 JSON and requires:

- `predicted_cluster.nodes`
- `load_balancer_input.n`
- `load_balancer_input.lam`
- `load_balancer_input.is_bursty`
- `load_balancer_input.burst_factor`
- `load_balancer_input.payload_per_work_unit_kb`
- per-node `effective_capacity` (or `mu`)
- per-node `network_mbps`
- per-node `ram_gb` and `capacity` if present; safe defaults are used for these optional metrics.

`load_balancer_input.n` is checked against the actual number of nodes.

## Outputs

The result contains:

- `selected_topology`
- `selection_status`
- `topology_graph` (the actual generated node/edge graph)
- candidate results for all five requested labels (or the special n=1/n=2 case)
- simulation counts and assumptions
- the exact Model-1 node references used for topology construction

## Validation

The package test suite covers:

- n=1
- n=2
- n=3 equivalence handling
- heterogeneous n>=4
- all 163 distinct Pi cluster configurations present in the current Model-1 planner baseline

## Usage

```powershell
cd TopologyPredictor_v1.1_FINAL
python predict_topology.py ..\model1_output.json
```

The `model1_output.json` should be the complete JSON emitted by Model 1.

To debug sequentially:

```powershell
python predict_topology.py ..\model1_output.json --sequential
```
