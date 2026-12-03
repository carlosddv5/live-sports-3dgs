"""Merge the background model and the player model into one scene by
concatenating their Gaussians.

Input:  background .ply and player .ply
Output: merged .ply
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "gaussian-splatting"))

import torch
from scene.gaussian_model import GaussianModel


def merge_gaussian_clouds(background_ply_path, players_ply_path, output_ply_path, sh_degree=3):
    background = GaussianModel(sh_degree)
    background.load_ply(background_ply_path)
    players = GaussianModel(sh_degree)
    players.load_ply(players_ply_path)

    merged = GaussianModel(sh_degree)
    merged._xyz = torch.cat([background._xyz, players._xyz], dim=0)
    merged._features_dc = torch.cat([background._features_dc, players._features_dc], dim=0)
    merged._features_rest = torch.cat([background._features_rest, players._features_rest], dim=0)
    merged._opacity = torch.cat([background._opacity, players._opacity], dim=0)
    merged._scaling = torch.cat([background._scaling, players._scaling], dim=0)
    merged._rotation = torch.cat([background._rotation, players._rotation], dim=0)
    # load_ply leaves active_sh_degree at 0. Setting it here only affects the
    # returned object: save_ply does not store it, so any script that loads the
    # merged .ply has to set it again (see the evaluation scripts).
    merged.active_sh_degree = sh_degree

    merged.save_ply(output_ply_path)
    print(f"Merged: {background._xyz.shape[0]} (background) + {players._xyz.shape[0]} (players) "
          f"= {merged._xyz.shape[0]} Gaussians -> {output_ply_path}")
    return merged


if __name__ == "__main__":
    merge_gaussian_clouds(
        background_ply_path="data/congelado/basket/output/point_cloud.ply",
        players_ply_path="data/pipeline_baloncesto/output/12%/Prueba/point_cloud_jugadores.ply",
        output_ply_path="data/pipeline_baloncesto/output/12%/Prueba/point_cloud.ply",
    )
