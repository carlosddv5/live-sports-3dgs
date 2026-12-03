# Live sports novel view synthesis with 3D Gaussian Splatting

This project renders a sports scene from camera positions that the real cameras do not cover, under a fixed compute budget of 1200 s per update on a laptop GPU. The scene is split into a static venue, reconstructed once before the match, and the players, reconstructed during the live stage and merged into the venue.

**Highlights**

- The venue model, built once before the match, renders the court and stands sharply from held-out cameras, while plain 3DGS with the same live budget comes out blurred.
- Measuring PSNR only inside the player masks showed that the full-image score (29.4 dB) was hiding the players. They cover 0.2% of the pixels and come out worse than with plain 3DGS (14.4 vs 20.1 dB).
- Depth Anything 3 was tested as a depth prior and dropped, because it gave no consistent gain within the budget.

**Status:** I am now improving the player reconstruction, which still shows halos (see [Known issue](#known-issue-halos-around-the-players)). The project started as my master's thesis (Universidad Nebrija, 2026).

![Held-out test camera 0005, 100% of the cameras, 1200 s budget](docs/images/comparison_view_0005.jpg)
*Held-out test camera, 1200 s budget. Sharp venue, players with halos still to fix.*

## How it works

```mermaid
flowchart LR
  subgraph offline["Before the match, no time limit"]
    A["Venue images<br/>players masked out"] --> B["3DGS training"] --> C[("Venue model")]
  end
  subgraph live["Live stage, 1200 s budget"]
    D["Camera images"] --> E["YOLO26n + SAHI<br/>detection"] --> F["SAM 2.1 Tiny<br/>segmentation"] --> G["3DGS training on<br/>player pixels only"] --> H[("Player model")]
  end
  C --> I["Merge Gaussians"]
  H --> I
  I --> J["Render any viewpoint"]
```

- **Offline stage.** 3DGS is trained on images of the venue where the players have alpha = 0, so only the court and stands are learned. There is no time limit, since this happens before the match.
- **Live stage.** Players are detected with YOLO26n and SAHI (sliced inference, because players are small in wide shots) and segmented with SAM 2.1 Tiny. A second 3DGS model is trained only on player pixels. Its Gaussians are then concatenated with the venue Gaussians.
- **Opacity penalty.** When only players are supervised, Gaussians outside the masks get no colour signal and turn into floaters. [`train_masked.py`](https://github.com/carlosddv5/gaussian-splatting/blob/live-sports/train_masked.py) renders the accumulated opacity and penalises it outside the player masks.
- **Time budget.** Perception and training share the 1200 s. Training is stopped by a timeout and the last saved checkpoint is kept.
- **Evaluation split.** 5% of the cameras are held out for testing, chosen by farthest point sampling so they are spread around the venue. The rest are split into nested training subsets of 12%, 35% and 100%.

## Current status (basketball)

Data: [BASKET-Multiview](https://humansensinglab.github.io/basket-multiview/data.html), a synthetic Unreal Engine 5 dataset with 89 cameras. The venue model is trained on plays `atc_1` and `atc_2`, the live stage runs on play `atc_3`. Results are the mean of 3 runs per setting, on 4 held-out cameras. PSNR, higher is better.

**Full image PSNR**

| Method | 12% cameras | 35% cameras | 100% cameras |
|---|---|---|---|
| Plain 3DGS | 18.06 | 20.60 | 21.49 |
| Venue + players | 22.45 | 23.04 | 24.67 |
| Venue + players, opacity penalty | 29.01 | 29.31 | 29.45 |
| Venue only, no players | 29.54 | 29.54 | 29.54 |

**PSNR inside the player masks**

| Method | 12% cameras | 35% cameras | 100% cameras |
|---|---|---|---|
| Plain 3DGS | 16.74 | 18.29 | 20.14 |
| Venue + players | 8.93 | 9.86 | 12.59 |
| Venue + players, opacity penalty | 10.90 | 13.11 | 14.38 |
| Venue only, no players | 15.02 | 15.02 | 15.02 |

What the numbers say:

- Players cover about 0.2% of each test image, so the full image PSNR is a venue score. The venue model alone scores higher than any variant that adds players.
- Inside the player masks, plain 3DGS is better at every camera level. The player model of this repository currently scores below rendering no players at all.
- Without a time limit (30,000 iterations, 100% of the cameras), plain 3DGS reaches 25.22 on the players and the player model 11.09. The gap is not only a matter of training time.
- The venue model is trained on the same 89 camera positions (in other plays), including the 4 test positions. Venue scores are therefore optimistic.

### Known issue: halos around the players

![Close-up of one player](docs/images/player_closeup_0005.jpg)

Likely cause: the players are trained alone over a black background. Their semi-transparent edges learn colours that only look right over black, and they glow once composited over the venue. The next step is to train the players with the frozen venue rendered behind them.

## Explored and not adopted: depth prior (football)

Data: [SoccerNet](https://www.soccer-net.org) Novel View Synthesis 2026, synthetic scene 5. Depth Anything 3 (DA3-SMALL, multi-view, conditioned on the known camera poses) provides a depth map per camera, used as extra supervision in 3DGS training. DA3 runs inside the same 1200 s budget. Mean of 3 runs, 21 held-out cameras, full image PSNR.

| Method | 12% cameras | 35% cameras | 100% cameras |
|---|---|---|---|
| Plain 3DGS | 21.15 | 20.37 | 16.69 |
| Depth prior | 21.37 | 20.24 | did not fit in the budget |

- The depth prior gives no consistent gain within the budget: +0.22 at 12% and -0.13 at 35%, where one of the three runs dropped to 18.80.
- At 100% of the cameras, DA3 and data loading use up the budget before training starts.
- With a fixed budget, more cameras make plain 3DGS worse (21.15 at 12%, 16.69 at 100%), since loading takes longer and each camera gets fewer iterations.
- In a single exploratory basketball run (12% of the cameras, 300 s budget), venue + players with the depth prior also scored lower than without it: 16.72 against 22.10.

All tables are generated by `experiments/summarize_results.py` and stored in [`results/`](results).

## Repository layout

```
src/
  background/     offline stage: masked venue images, merged scene, venue training
  basketball/     live stage, plain 3DGS baseline, evaluation (BASKET-Multiview)
  football/       depth prior pipeline, baseline and evaluation (SoccerNet NVS)
  depth_prior/    Depth Anything 3 inference and depth map export
utils/            COLMAP reading and writing, RGB + mask to RGBA
experiments/      diagnostics, timing and the results summary
results/          metrics tables (CSV)
gaussian-splatting/   submodule, fork of the Inria code with three changes
sam2/                 submodule
Depth-Anything-3/     submodule
```

The three changes in the [gaussian-splatting fork](https://github.com/carlosddv5/gaussian-splatting/commits/live-sports) are each in their own commit: the test split read from `test.txt`, a guard against a division by zero in `make_depth_scale.py`, and `train_masked.py`.

## Installation

Tested on Windows 11 with an RTX 4060 Laptop GPU (8 GB), Python 3.12, CUDA 12.8 and PyTorch 2.7.

```bash
git clone --recursive https://github.com/carlosddv5/live-sports-3dgs.git
cd live-sports-3dgs
conda env create -f environment.yml
conda activate live-sports-3dgs
pip install ./gaussian-splatting/submodules/diff-gaussian-rasterization ./gaussian-splatting/submodules/simple-knn ./gaussian-splatting/submodules/fused-ssim
pip install -e ./sam2 -e ./Depth-Anything-3
```

Model weights:

- SAM 2.1 Hiera Tiny: download [`sam2.1_hiera_tiny.pt`](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt) into `sam2/checkpoints/`.
- YOLO26n: place `yolo26n.pt` from Ultralytics in `models/`.
- DA3-SMALL: downloaded automatically from Hugging Face on first use.

Expected data layout:

```
data/raw/Basket_Dataset/atc_1, atc_2, atc_3   each with rgb/, masks/, cameras/
data/raw/SN-NVS-2026/scene-5                  images/ and sparse/0/
```

## Usage

Run every script from the repository root.

```bash
# Basketball, offline stage (once)
python src/background/batch_mask_to_alpha.py
python src/background/prepare_merged_scene.py
python src/background/train_background.py

# Basketball, one scene per camera level (once)
python src/basketball/setup_scenes.py

# Basketball, live stage: 3 levels x 3 runs x 1200 s per method
python src/basketball/run_basketball_experiment.py
python src/basketball/run_basketball_penalty_experiment.py

# Football
python src/football/run_football_baseline_experiment.py
python src/football/run_football_experiment.py

# Tables in results/
python experiments/summarize_results.py
```

## Limitations

- Synthetic data only, one scene per dataset and few test views (4 in basketball, 21 in football).
- The venue model sees every camera position of the rig, so venue metrics are optimistic.
- The budget is tied to the GPU. The same 1200 s give a different number of iterations on other hardware.
- Training is stopped by a process timeout, and the frequent checkpoints (every 10 iterations at first) take part of the budget.
- In the depth prior runs, DA3 also receives the test images as input views.
- The scripts that produced the camera sampling CSVs and the football scene folders are not in the repository yet.
- Paths are set in the `__main__` block of each script and assume the data layout above.

## Roadmap

- Train the players over the frozen venue to remove the halos.
- Compute the player-region metrics inside the evaluation instead of from saved renders.
- Add the camera sampling and football scene setup scripts.
- Check the elapsed time inside the training loop instead of stopping the process.
- Command line arguments instead of paths in `__main__`.
- Test on real multi-camera footage.

## Related work

BASKET-Multiview was released with *Echoes of the Coliseum: Towards 3D Live Streaming of Sports Events* (SIGGRAPH 2025), which works on the same goal.

## Licenses

- The code in `src/`, `utils/` and `experiments/` is under the [MIT license](LICENSE).
- [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Inria and MPII) is licensed for non-commercial research and evaluation only. The fork keeps that license, and the full pipeline depends on it.
- SAM 2, Depth Anything 3, Ultralytics YOLO and SAHI keep their own licenses.
