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

## Toronto

`demo/index.html` is a flight through a model of central Toronto, built from the City's building outlines, heights and aerial photo. The arrow keys turn, climb and dive. The view is coloured by the depth the network predicts from that view alone, with the distance to the nearest surfaces marked. A corner view shows the car from the side. The bar at the bottom moves back through the flight.

The network runs in `scripts/serve.py` on the same machine, on 512x288 pictures of the view. For this page the KITTI network was fine-tuned for 2,400 steps on 1,577 stereo pairs rendered from the model at 640x352, since its buildings do not look like real ones. Within 6 m of a wall the page shows the model's own distance, because the network cannot judge a blank wall that fills the view.

## Video

`demo/video.html` shows the network on 30 seconds of real drone video of San Francisco. It opens on the Golden Gate Bridge from the Marin headland, then flies down Market Street to the Ferry Building. The video fills the screen, coloured by predicted depth. A corner view shows a car flying the drone's path through a model of the same place.

The network is the one trained on KITTI road scenes, with no further training. Sky is detected in each frame and set to the far end of the scale.

The drone's path on Market Street comes from structure from motion. Its walls are matched to the city's building outlines, which gives the path's place and scale in metres. The walls lie 1.5 m from the outlines on average. Against the 96,000 points of that reconstruction, the network orders near and far with rank correlation 0.91, and reads 0.53 of the true distance at every range. The page multiplies its distances by 1.87, the one number that corrects this. The median error is then 23%.

The path at the bridge is solved from the bridge's published dimensions, and the headland's shape from that path. The headland comes out 137 to 146 m high. Here the network orders the hill, the near tower and the far tower correctly, but its distances are 5 to 12 times too short, so the page shows colour without distances for this part.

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

# Toronto, then open http://localhost:8484
python scripts/toronto.py runs/toronto demo/data/city
python scripts/serve.py 8484
# With EYE in demo/sense.js set to 640x352, open collect.html?split=train&count=1600, then collect.html?split=test&count=80. Then fine-tune
python scripts/adapt.py runs/toronto weights/demo.pt weights/toronto.pt

# Video, then open http://localhost:8484/video.html
# runs/gate/source.mp4 is the Pexels clip at 2560x1440. runs/street/source.webm is the Commons video at 1080p.
(cd scripts && python video_cut.py ../runs/gate/source.mp4 ../runs/street/source.webm ../runs)
python scripts/bridge_path.py runs/gate/source.mp4 runs/gate/path.npz
python scripts/flight_path.py runs/street/clip.mp4 runs/street/path.npz 0.4258 0.008
python scripts/video_depth.py runs/gate/source.mp4 weights/demo.pt runs/gate
python scripts/video_depth.py runs/street/clip.mp4 weights/demo.pt runs/street
python scripts/flight_pack.py runs/gate runs/street demo/data/sf
swift scripts/video_join.swift runs/joined.mp4 demo/data/sf/clip.mp4 180
python scripts/serve.py 8484
```

## Credits

- C. Godard, O. Mac Aodha, G. Brostow. *Unsupervised Monocular Depth Estimation with Left-Right Consistency.* CVPR 2017.
- J. Watson, M. Firman, G. Brostow, D. Turmukhambetov. *Self-Supervised Monocular Depth Hints.* ICCV 2019.
- M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* 2023. Weights under Apache 2.0.
- A. Geiger, P. Lenz, C. Stiller, R. Urtasun. *Vision meets Robotics: The KITTI Dataset.* IJRR 2013. KITTI is licensed CC BY-NC-SA 3.0 for non-commercial use and is not included here.
- Bridge video: [Mikhail Nilov](https://www.pexels.com/video/drone-footage-of-the-golden-gate-bridge-8320073/), Pexels licence. It is not included here.
- Street video: [the Dronalist](https://commons.wikimedia.org/wiki/File:FPV_drone_video_of_Downtown,_San_Francisco,_USA.webm), CC BY 3.0, cut and recoloured. It is not included here.
- San Francisco building outlines and heights: City and County of San Francisco, public domain.
- Toronto building outlines, heights and aerial photo: City of Toronto. Contains information licensed under the Open Government Licence – Toronto.
- The pages use three.js (MIT).
