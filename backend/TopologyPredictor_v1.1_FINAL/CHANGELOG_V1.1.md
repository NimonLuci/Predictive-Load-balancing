# Topology Predictor v1.1 Changes

- Fixed n=2 output to a single normalized `point_to_point` candidate schema.
- Added deterministic canonical topology selection for physically equivalent small-n graphs.
- For n=3, equivalent aliases are reported but no longer compete as separate labels for selection.
- Selected topology graph is always resolved through its canonical representative.
- Added explicit `candidate_physical_graph_count` and `selection_status` fields.
- Preserved concurrent ProcessPoolExecutor simulation for n>=3 unique topology graphs.
- Kept the current topology simulator explicitly scoped as a network-level baseline pending topology-aware Model 2 integration.
