"""Pack a flight for the browser page in demo/.

    python scripts/flight_export.py runs/flight demo/data --storey 0.281

--storey is the height of one building storey in path units. Distances are scaled so that a storey is 4 m.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flight_path import depth_in
from flight_scene import SIZE

EVERY, COLUMNS, TILE = 3, 12, (320, 176)        # frames between depth maps, atlas layout
NEAR, FAR = 10, 2000                            # metres covered by the 8-bit maps, on a log scale
CELL = 0.1


def atlas(maps):
    rows = -(-len(maps) // COLUMNS)
    sheet = np.zeros((rows * TILE[1], COLUMNS * TILE[0]), np.uint8)
    for i, m in enumerate(maps):
        y, x = i // COLUMNS * TILE[1], i % COLUMNS * TILE[0]
        sheet[y:y + TILE[1], x:x + TILE[0]] = cv2.resize(m, TILE, interpolation=cv2.INTER_AREA)
    return Image.fromarray(sheet), rows


def targets(obs, points, keys, want=6, apart=3.2):
    """Well-spread points that stay in view for long, chosen so that several are visible at any time."""
    ci, pi = obs[:, 0].astype(int), obs[:, 1].astype(int)
    seen = np.zeros((len(points), keys), bool)
    seen[pi, ci] = True
    inside = (np.abs(obs[:, 2]) < 560) & (np.abs(obs[:, 3]) < 280)
    seen[pi[~inside], ci[~inside]] = False
    reach = np.linalg.norm(points, axis=1)
    seen[reach > 30] = False
    chosen, cover = [], np.zeros(keys)
    while len(chosen) < 14:
        gain = (seen * np.maximum(0, want - cover)).sum(1).astype(float)
        for c in chosen:
            gain[np.linalg.norm(points - points[c], axis=1) < apart] = 0
        best = int(gain.argmax())
        if gain[best] < 15:
            break
        chosen.append(best)
        cover += seen[best]
    return chosen, seen, cover


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("flight"), a.add_argument("out"), a.add_argument("--storey", type=float, required=True)
    a = a.parse_args()
    flight, out = Path(a.flight), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p, s = np.load(flight / "path.npz"), np.load(flight / "scene.npz")
    metres, step = 4 / a.storey, int(p["step"])
    factor = metres / float(s["scale"])
    cameras, obs, points = p["cameras"], p["observations"], p["points"]
    maps = s["maps"].astype(np.float32)
    depth = float(p["focal"]) * 0.532 / np.maximum(maps, 1e-5) * factor
    code = np.log(depth.clip(NEAR, FAR) / NEAR) / np.log(FAR / NEAR)
    sheet, rows = atlas([(255 * c).round().astype(np.uint8) for c in code[::EVERY]])
    sheet.save(out / "depth.webp", quality=88)
    atlas([(255 * u.astype(np.float32).clip(0, 0.5) * 2).round().astype(np.uint8) for u in s["unsure"][::EVERY]])[0].save(
        out / "unsure.webp", quality=80)

    R = [cv2.Rodrigues(c[:3])[0] for c in cameras]
    centre = np.array([-r.T @ c[3:] for r, c in zip(R, cameras)])
    chosen, seen, cover = targets(obs, points, len(cameras))
    print("targets in view per keyframe:", cover.min(), "to", cover.max())
    w, h = p["size"]
    marks = []
    for c in chosen:
        rows_ = obs[obs[:, 1] == c]
        mark = {"at": (points[c] * metres).round(2).tolist(), "keys": [], "xy": [], "predicted": [], "motion": []}
        for k, _, x, y in rows_:
            k = int(k)
            if not seen[c, k]:
                continue
            u, v = int((x / w + 0.5) * SIZE[0]), int((y / h + 0.5) * SIZE[1])
            ray = np.sqrt(1 + (x * x + y * y) / (float(p["focal"]) * w) ** 2)
            patch = depth[max(0, k * step - 1):k * step + 2, max(0, v - 2):v + 3, max(0, u - 2):u + 3]
            mark["keys"].append(k)
            mark["xy"].append([round(x / w + 0.5, 4), round(y / h + 0.5, 4)])
            mark["predicted"].append(round(float(np.median(patch) * ray), 1))
            mark["motion"].append(round(float(depth_in(cameras[k][None], points[c][None])[0] * ray * metres), 1))
        marks.append(mark)
        print(f"  target {c}: keyframes {mark['keys'][0]}-{mark['keys'][-1]}, network {np.median(mark['predicted']):.0f} m, "
              f"motion {np.median(mark['motion']):.0f} m")

    cloud = s["cloud"]
    cells = np.unique(np.floor(cloud / CELL).astype(np.int16), axis=0, return_index=True)
    grey = s["colour"][cells[1]].astype(float) @ (0.3, 0.59, 0.11)
    np.column_stack([cells[0], grey.round().astype(np.int16)]).astype("<i2").tofile(out / "scene.bin")
    (out / "flight.json").write_text(json.dumps({
        "rate": float(p["rate"]), "frames": int(p["frames"]), "step": step, "every": EVERY, "columns": COLUMNS, "rows": rows,
        "near": NEAR, "far": FAR, "focal": float(p["focal"]), "aspect": float(w / h), "cell": CELL * metres, "metres": metres,
        "factor": factor, "position": (centre * metres).round(3).tolist(), "rotation": [r.round(5).ravel().tolist() for r in R],
        "marks": marks}))
    shutil.copy(flight / "clip.mp4", out / "clip.mp4")
    for f in sorted(out.iterdir()):
        print(f"  {f.name:12s} {f.stat().st_size / 1e6:.2f} MB")
