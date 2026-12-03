"""Collect the metrics of every run into the CSV tables in results/.

Reads the metricas.txt written by the evaluation scripts and, for basketball,
adds the player-region PSNR from evaluate_player_region.py. Values are the mean
and standard deviation over the repetitions of each method and camera level.

Output: results/basketball.csv and results/football.csv
"""
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src", "basketball"))
from evaluate_player_region import evaluate_player_region

LEVELS = ["12%", "35%", "100%"]
BASKETBALL = {
    "plain_gs": "data/pipeline_baloncesto/gs_puro",
    "masked_players": "data/pipeline_baloncesto/mascaras",
    "masked_players_opacity_penalty": "data/pipeline_baloncesto/mascara_penalizada",
}
FOOTBALL = {
    "plain_gs": "data/pipeline_futbol/baseline",
    "depth_prior": "data/pipeline_futbol/output",
}
# Single runs: (folder, camera level). The background model does not depend on
# the camera level of the live stage.
DIAGNOSTICS = {
    "background_only": ("data/pipeline_baloncesto/diagnostico/solo_fondo", "any"),
    "plain_gs_no_time_limit": ("data/pipeline_baloncesto/diagnostico/gs_puro_100_30000", "100%"),
    "masked_players_no_time_limit": ("data/pipeline_baloncesto/diagnostico/mascaras_100_30000", "100%"),
}


def read_metrics(run_dir):
    """Mean PSNR, SSIM and LPIPS from a metricas.txt (Spanish or English labels)."""
    text = open(os.path.join(run_dir, "metricas.txt"), encoding="utf-8").read()
    values = {}
    for metric in ("PSNR", "SSIM", "LPIPS"):
        match = re.search(rf"(?:{metric} medio|Mean {metric}): ([\d.]+)", text)
        values[metric.lower()] = float(match.group(1))
    return values


def summarize(rows, method, level, run_dirs, with_player_region):
    metrics = [read_metrics(d) for d in run_dirs]
    row = {
        "method": method, "level": level, "runs": len(run_dirs),
        "psnr_mean": np.mean([m["psnr"] for m in metrics]),
        "psnr_std": np.std([m["psnr"] for m in metrics]),
        "ssim_mean": np.mean([m["ssim"] for m in metrics]),
        "lpips_mean": np.mean([m["lpips"] for m in metrics]),
    }
    if with_player_region:
        regions = [evaluate_player_region(d) for d in run_dirs]
        row["player_psnr_mean"] = np.mean([r["player_psnr"] for r in regions])
        row["player_psnr_std"] = np.std([r["player_psnr"] for r in regions])
        row["background_psnr_mean"] = np.mean([r["background_psnr"] for r in regions])
    rows.append(row)


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"Written: {path}")


if __name__ == "__main__":
    basketball_rows = []
    for method, root in BASKETBALL.items():
        for level in LEVELS:
            run_dirs = sorted(glob.glob(os.path.join(root, level, "prueba*")))
            summarize(basketball_rows, method, level, run_dirs, with_player_region=True)
    for method, (run_dir, level) in DIAGNOSTICS.items():
        summarize(basketball_rows, method, level, [run_dir], with_player_region=True)
    write_csv("results/basketball.csv", basketball_rows)

    football_rows = []
    for method, root in FOOTBALL.items():
        for level in LEVELS:
            run_dirs = sorted(d for d in glob.glob(os.path.join(root, level, "prueba*"))
                              if os.path.exists(os.path.join(d, "metricas.txt")))
            if run_dirs:
                summarize(football_rows, method, level, run_dirs, with_player_region=False)
    write_csv("results/football.csv", football_rows)
