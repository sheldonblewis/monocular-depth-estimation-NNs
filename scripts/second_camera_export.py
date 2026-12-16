"""Pack the validation drives for demo/second.html. Run second_camera.py with "test" first for the chart.

    python scripts/second_camera_export.py data/kitti weights/demo.pt demo/data/second
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from second_camera import TILE, StereoPairs, measure

NEAR, FAR = 3, 80                # metres covered by the 8-bit maps, on a log scale; 0 marks no stereo match

if __name__ == "__main__":
    root, weights, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    data = StereoPairs(root, "val", size=(640, 192))
    _, mono, stereo, scores, points = measure(data, weights)
    outline = {p[0]: p for p in points if p[1] == "outline"}
    rng, drives, packed, start = np.random.default_rng(0), {}, [], 0
    rank = lambda x: x.argsort().argsort()
    for i, name in enumerate(data.names):
        drive = name[:21]
        (out / drive).mkdir(parents=True, exist_ok=True)
        p = data.params(name)
        fb = p["focal"] * p["baseline"] / p["width"]
        code = lambda d: 1 + np.round(254 * np.log((fb / np.maximum(d, 1e-6)).clip(NEAR, FAR) / NEAR) / np.log(FAR / NEAR))
        both = np.vstack([code(mono[i]), np.where(stereo[i] > 0, code(stereo[i]), 0)]).astype(np.uint8)
        frame = f"{drive}/{name[22:]}"
        Image.open(Path(root) / "left" / f"{name}.jpg").convert("RGB").resize((1120, 336), Image.LANCZOS).save(out / f"{frame}.jpg", quality=80)
        Image.fromarray(both).save(out / f"{frame}.webp", lossless=True)
        # Outline points as x, y, and two bits: wrong with the network, wrong with stereo.
        if i in outline:
            _, _, _, one, two, x, y = outline[i]
            packed.append(np.column_stack([x, y, one + 2 * two]).astype("<u2"))
        count = len(packed[-1]) if i in outline else 0
        drives.setdefault(drive, []).append({"frame": frame, "points": [start, count], "chosen": rank(scores["edges"][i]).tolist(),
                                             "random": rng.permutation(scores["edges"].shape[1]).tolist()})
        start += count
    np.concatenate(packed).tofile(out / "points.bin")
    test = json.loads(Path("runs/second_camera_test.json").read_text())["fine"]
    (out / "second.json").write_text(json.dumps({"near": NEAR, "far": FAR, "tile": TILE, "size": [640, 192], "rate": 5, "test": test,
                                                 "drives": drives}))
    print({k: len(v) for k, v in drives.items()}, f"{sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.0f} MB, {start} points")
