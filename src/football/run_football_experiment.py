"""Football depth prior runs: run_football_pipeline at 12%, 35% and 100% of the
cameras, 3 repetitions each, then evaluation on the ground truth cameras.
Runs that already have a metricas.txt are skipped.

Output: data/pipeline_futbol/output/<level>/prueba<N>/
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "utils"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "depth_prior"))

from run_football_pipeline import run_football_pipeline
from evaluate_football import evaluate_football

LEVELS = ["12%", "35%", "100%"]
REPETITIONS = [1, 2, 3]


def run_football_experiment(time_budget):
    for level in LEVELS:
        for rep in REPETITIONS:
            run_dir = f"data/pipeline_futbol/output/{level}/prueba{rep}"
            ply_path = os.path.join(run_dir, "point_cloud.ply")
            source_path = f"data/pipeline_futbol/escenas/{level}"

            if os.path.exists(os.path.join(run_dir, "metricas.txt")):
                print(f"{level} run {rep}: already done, skipping")
                continue

            print(f"\n{'='*40}\n{level}  run {rep}\n{'='*40}")

            if not os.path.exists(ply_path):
                run_football_pipeline(level=level, time_budget=time_budget, output_path=ply_path)
            else:
                print(f"{ply_path} already exists, only evaluating")
            evaluate_football(ply_path=ply_path, source_path=source_path, run_dir=run_dir)

    print("\nExperiment finished. Results in data/pipeline_futbol/output/<level>/prueba<N>/")


if __name__ == "__main__":
    TIME_BUDGET = 1200  # seconds
    run_football_experiment(TIME_BUDGET)
