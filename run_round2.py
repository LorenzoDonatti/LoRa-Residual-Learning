"""Reproduce the six analyses in the current manuscript, starting from the pinned public inputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
V1_STAGES = ("controls", "tuning", "spatial", "gateways", "counts")
STAGES = ("selection", "geometry", "terrain", "neural", "inference", "censoring")
REQUIRES = {"selection": V1_STAGES, "geometry": ("controls", "gateways"), "terrain": (), "neural": (), "inference": ("controls", "spatial", "tuning"),
            "censoring": ("controls",)}


def execute(script, arguments, env):
    subprocess.run([sys.executable, str(script), *map(str, arguments)], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", choices=STAGES, nargs="+", default=STAGES)
    parser.add_argument("--v1", type=Path, default=ROOT / "results/revision_v1", help="Directory for previous-stage fits and assignments")
    parser.add_argument("--output", type=Path, default=ROOT / "results/round2")
    parser.add_argument("--check-only", action="store_true", help="Verify packaged reference results offline without fitting")
    args = parser.parse_args()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.check_only:
        execute(ROOT / "reference/round2/verify.py", [], env)
        return
    base, output = args.v1.resolve(), args.output.resolve()
    required = {dep for stage in args.stages for dep in REQUIRES[stage]}
    missing = []
    for stage in V1_STAGES:
        marker = base / (stage + "_complete.json")
        if stage in required and (not marker.exists() or not json.loads(marker.read_text()).get("complete")):
            missing.append(stage)
    # This runner verifies the exact source and survey hashes before fitting any stage.
    arguments = ["--output", base, "--stages", *missing] if missing else ["--check-only"]
    execute(ROOT / "run_revision.py", arguments, env)
    for stage in dict.fromkeys(args.stages):
        values = ["--output", output / stage]
        if stage == "selection":
            values.extend(["--base", base])
        elif stage in ("inference", "censoring", "geometry"):
            values.extend(["--v1", base])
        elif all((base / "controls" / f"r500_s{s}/assignments.npz").is_file() for s in (0, 1, 3, 4)):
            values.extend(["--assignments", base / "controls"])
        print(f"Running {stage}", flush=True)
        execute(ROOT / "revision/round2" / (stage + ".py"), values, env)


if __name__ == "__main__":
    main()
