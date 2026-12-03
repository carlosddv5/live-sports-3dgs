"""Football baseline runs: plain gaussian-splatting at 12%, 35% and 100% of the
cameras, 3 repetitions each, with the same time budget as the depth prior
pipeline. Runs that already have a metricas.txt are skipped.

Output: data/pipeline_futbol/baseline/<level>/prueba<N>/
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "utils"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "gaussian-splatting"))

from train_plain_gs_football import train_plain_gs_football
from evaluate_football import evaluate_football

LEVELS = ["12%", "35%", "100%"]
REPETITIONS = [1, 2, 3]


def run_football_baseline_experiment(time_budget):
    for level in LEVELS:
        for rep in REPETITIONS:
            run_dir = f"data/pipeline_futbol/baseline/{level}/prueba{rep}"
            ply_path = os.path.join(run_dir, "point_cloud.ply")
            source_path = f"data/pipeline_futbol/escenas/{level}"

            if os.path.exists(os.path.join(run_dir, "metricas.txt")):
                print(f"{level} run {rep}: already done, skipping")
                continue

            print(f"\n{'='*40}\nBASELINE {level}  run {rep}\n{'='*40}")

            if not os.path.exists(ply_path):
                train_plain_gs_football(level=level, time_budget=time_budget, output_path=ply_path)
            else:
                print(f"{ply_path} already exists, only evaluating")
            evaluate_football(ply_path=ply_path, source_path=source_path, run_dir=run_dir)

    print("\nBaseline finished. Results in data/pipeline_futbol/baseline/<level>/prueba<N>/")


if __name__ == "__main__":
    TIME_BUDGET = 1200  # seconds, same as the depth prior pipeline
    run_football_baseline_experiment(TIME_BUDGET)
