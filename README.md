# Monocular depth estimation, learned from stereo pairs

A network that estimates metric depth from a single image. It is trained only on stereo pairs, with no depth labels: it predicts disparity from the left image, and the loss measures how well that disparity rebuilds one view from the other.

The target application is AR occlusion: drawing a virtual object so that real objects in front of it hide it. This needs accurate depth exactly at object outlines, where single-image networks tend to be blurry.

**Status: work in progress.**

## Approach

- **Self-supervised stereo loss** (Godard et al. 2017): structural similarity, edge-aware smoothness, and left-right consistency.
- **Coarse-to-fine decoder.** Each scale corrects the disparity of the coarser one. Predicting every scale separately left the full-resolution output stuck at a flat plane.
- **DINOv2 encoder** (Oquab et al. 2023), frozen or with its last blocks fine-tuned.
- **Stereo hints** (Watson et al. 2019): classical semi-global matching on the training pairs acts as an extra teacher, used only where it explains the images better than the network does.

## Measuring occlusion

Standard depth metrics barely notice blurry outlines. `depth/edges.py` takes LiDAR points near large depth jumps, places a virtual object halfway between the near and far side, and counts how often a point ends up on the wrong side of it.

Results on 210 validation images from three KITTI drives not used for training:

| | Wrong side near outlines | Mean relative error |
|---|---|---|
| First model: frozen DINO ViT-S/16, 640x192 | 40.6% | 0.144 |
| Frozen DINOv2 ViT-S/14, 640x192 | 39.6% | 0.126 |
| + fine-tune the last 4 encoder blocks | 40.6% | 0.123 |
| + stereo hints | 37.9% | 0.122 |
| + denser encoder features (stride 8) | **33.1%** | **0.104** |

Each row adds one change to the row above, trained for 10 epochs with one random seed. Scores are from the last epoch. They change by one to three points between epochs, so small differences are not meaningful.

On every fifth of these images, the stereo hints are wrong at 19.6% of outline points, counting only points where a match was found. They use both images, so they show roughly how much there is to learn.

## A second camera only where needed

`scripts/second_camera.py` gives part of each image classical stereo depth from a second camera and keeps the network's depth elsewhere. The parts are 16x16 tiles, chosen from the left image alone. "Depth steps" picks the tiles where the predicted depth changes most. It was chosen on the validation images. Results on 697 test images from 28 drives not used for training, best network:

| Share of tiles with stereo | 0% | 10% | 20% | 30% | 50% | 100% |
|---|---|---|---|---|---|---|
| Wrong side near outlines, depth steps | 34.1% | 30.8% | 28.5% | 27.0% | 25.7% | 24.7% |
| Wrong side near outlines, random tiles | 34.1% | 33.1% | 32.1% | 31.3% | 29.3% | 24.7% |
| Mean relative error, depth steps | 0.098 | 0.096 | 0.094 | 0.092 | 0.090 | 0.087 |
| Mean relative error, random tiles | 0.098 | 0.097 | 0.096 | 0.095 | 0.093 | 0.087 |

At 30% of tiles, depth steps is 4.3 points better than random near outlines (95% interval over drives 3.8 to 4.8). Choosing whole frames this way is no better than choosing frames at random.

`demo/second.html` shows this on three validation drives, with a slider for the share of tiles.

## Flight demo

`demo/` shows the network on a drone video of a city. One view is the video with predicted depth and distances. The other is a simulation in which a grey car flies the drone's path, with lines to the buildings it measures.

The path and the buildings come from structure from motion on the video. The network was trained on road scenes only. On this clip it ranks near and far correctly (rank correlation 0.78) and exaggerates the difference between them: the median error is 52% after matching the overall scale.

## Use

```bash
pip install -r requirements.txt

# KITTI subset: downloads 9.2 GB, keeps about 1 GB
python -m depth.prepare_kitti --out data/kitti

# Encoder weights
mkdir -p weights
curl -o weights/dinov2_vits14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth

# Train four versions, adding one upgrade at a time
python scripts/compare.py data/kitti runs/compare

# A virtual ball behind real objects, as a GIF
python scripts/occlusion.py runs/compare/D_dense/weights.pt drive_0005 --tune 4 --stride 8
```

```bash
# Second camera test
cp runs/compare/D_dense/weights.pt weights/demo.pt
python scripts/second_camera.py data/kitti weights/demo.pt test

# Its page, then open http://localhost:8484/second.html
python scripts/second_camera_export.py data/kitti weights/demo.pt demo/data/second
python scripts/serve.py 8484

# Flight demo, then open http://localhost:8484
mkdir -p runs/flight
curl -o runs/flight/clip.mp4 https://assets.mixkit.co/videos/49832/49832-720.mp4
python scripts/flight_path.py runs/flight/clip.mp4 runs/flight/path.npz
python scripts/flight_scene.py runs/flight/clip.mp4 runs/flight/path.npz weights/demo.pt runs/flight
python scripts/flight_export.py runs/flight demo/data --storey 0.281
python scripts/serve.py 8484
```

## Credits

- C. Godard, O. Mac Aodha, G. Brostow. *Unsupervised Monocular Depth Estimation with Left-Right Consistency.* CVPR 2017.
- J. Watson, M. Firman, G. Brostow, D. Turmukhambetov. *Self-Supervised Monocular Depth Hints.* ICCV 2019.
- M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* 2023. Weights under Apache 2.0.
- A. Geiger, P. Lenz, C. Stiller, R. Urtasun. *Vision meets Robotics: The KITTI Dataset.* IJRR 2013. KITTI is licensed CC BY-NC-SA 3.0 for non-commercial use and is not included here.
- Drone video: Mixkit, [Big buildings of a sunny city from above](https://mixkit.co/free-stock-video/big-buildings-of-a-sunny-city-from-above-49832/), Mixkit Stock Video Free License. It is not included here.
- The page uses three.js (MIT).
