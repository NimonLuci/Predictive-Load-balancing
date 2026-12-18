from __future__ import annotations

import argparse
import json
from pathlib import Path

from topology_predictor import TopologyPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Select a topology from a Model-1 JSON output.")
    parser.add_argument("model1_json", type=Path, help="Path to complete Model-1 JSON output")
    parser.add_argument("--workers", type=int, default=5, help="Maximum concurrent topology simulations")
    parser.add_argument("--sequential", action="store_true", help="Disable parallel topology simulation")
    args = parser.parse_args()

    model1_output = json.loads(args.model1_json.read_text(encoding="utf-8"))
    predictor = TopologyPredictor(max_workers=args.workers, parallel=not args.sequential, executor="process")
    result = predictor.predict(model1_output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
