# Monocular depth estimation, learned from stereo pairs

A network that estimates metric depth from a single image. It is trained only on stereo pairs, with no depth labels: it predicts disparity from the left image, and the loss measures how well that disparity rebuilds one view from the other.

The target application is AR occlusion: drawing a virtual object so that real objects in front of it hide it. This needs accurate depth exactly at object outlines, where single-image networks tend to be blurry.

**Status: work in progress.** The comparison of the upgrades below is still running.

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

On every fifth of these images, the stereo hints are wrong at 19.6% of outline points, counting only points where a match was found. They use both images, so they show roughly how much there is to learn.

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

## Credits

- C. Godard, O. Mac Aodha, G. Brostow. *Unsupervised Monocular Depth Estimation with Left-Right Consistency.* CVPR 2017.
- J. Watson, M. Firman, G. Brostow, D. Turmukhambetov. *Self-Supervised Monocular Depth Hints.* ICCV 2019.
- M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* 2023. Weights under Apache 2.0.
- A. Geiger, P. Lenz, C. Stiller, R. Urtasun. *Vision meets Robotics: The KITTI Dataset.* IJRR 2013. KITTI is licensed CC BY-NC-SA 3.0 for non-commercial use and is not included here.
