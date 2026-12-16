"""Build our KITTI subset: choose frames, download only those, and cache them small.

    python -m depth.prepare_kitti --choose-frames               # rewrite splits/ (already done)
    python -m depth.prepare_kitti --out data/kitti              # full subset
    python -m depth.prepare_kitti --out data/sample --limit 12  # a few frames per split

Re-running resumes: frames already on disk are skipped.
"""
import argparse
import io
import json
import os
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .kitti_geometry import camera_params, parse_calib, project_velodyne
from .remote_zip import RemoteZip

KITTI = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/"
SPLITS = "https://raw.githubusercontent.com/mrharicot/monodepth/master/utils/filenames/eigen_{}_files.txt"

SIZE = (640, 192)           # cached width, height
MAX_TRAIN_PER_DRIVE = 150   # otherwise two long drives supply about 42% of the frames
MAX_VAL_PER_DRIVE = 70
# The standard validation list shares its drives with training, so its frames are near
# duplicates of training frames. We hold out whole drives instead.
VAL_DRIVES = ("2011_09_26_drive_0005", "2011_09_26_drive_0032", "2011_09_26_drive_0035")
MIN_SPEED = 0.5             # m/s; a parked car records the same view again and again
SPLIT_DIR = Path(__file__).resolve().parents[1] / "splits"


def download(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def evenly(items, n):
    """At most n items, evenly spaced."""
    if len(items) <= n:
        return list(items)
    return [items[i] for i in np.linspace(0, len(items) - 1, n).round().astype(int)]


def read_split(name):
    """Eigen split list -> sorted [(drive, frame)], e.g. ('2011_09_26_drive_0002', '0000000069')."""
    frames = set()
    for line in download(SPLITS.format(name)).decode().splitlines():
        parts = line.split()[0].split("/")
        frames.add((parts[1].replace("_sync", ""), Path(parts[-1]).stem))
    return sorted(frames)


def open_drives(drives, pool):
    return dict(zip(drives, pool.map(lambda d: RemoteZip(f"{KITTI}{d}/{d}_sync.zip"), drives)))


def choose_frames(workers=64):
    """Pick the subset from the Eigen lists and save it in splits/."""
    candidates = read_split("train")
    with ThreadPoolExecutor(workers) as pool:
        archives = open_drives(sorted({d for d, _ in candidates}), pool)

        def speed(item):      # forward speed is field 8 of the GPS/IMU record
            drive, frame = item
            record = archives[drive].read(f"{drive[:10]}/{drive}_sync/oxts/data/{frame}.txt")
            return float(record.split()[8])
        moving = [c for c, v in zip(candidates, pool.map(speed, candidates)) if v >= MIN_SPEED]

    by_drive = defaultdict(list)
    for drive, frame in moving:
        by_drive[drive].append((drive, frame))
    split = {"train": [], "val": [], "test": read_split("test")}
    for drive, frames in sorted(by_drive.items()):
        if drive in VAL_DRIVES:
            split["val"] += evenly(frames, MAX_VAL_PER_DRIVE)
        else:
            split["train"] += evenly(frames, MAX_TRAIN_PER_DRIVE)
    drives = {name: {d for d, _ in frames} for name, frames in split.items()}
    assert not (drives["train"] & drives["val"] or (drives["train"] | drives["val"]) & drives["test"])
    print(f"{len(candidates)} candidates, {len(moving)} moving")
    for name, frames in split.items():
        print(f"{name}: {len(frames)} frames from {len(drives[name])} drives")
        write_split(SPLIT_DIR, name, frames)


def write_split(folder, name, frames):
    write_atomic(folder / f"{name}.txt", "".join(f"{d}_{f}\n" for d, f in frames).encode())


def load_split(name):
    return [tuple(line.rsplit("_", 1)) for line in (SPLIT_DIR / f"{name}.txt").read_text().split()]


def load_calibration(date):
    with zipfile.ZipFile(io.BytesIO(download(f"{KITTI}{date}_calib.zip"))) as z:
        return (parse_calib(z.read(f"{date}/calib_cam_to_cam.txt").decode()),
                parse_calib(z.read(f"{date}/calib_velo_to_cam.txt").decode()))


def write_atomic(path, data):
    """Write then rename, so an interrupted run never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def prepare_frame(archive, drive, frame, calibration, out, with_depth):
    """Cache one stereo pair (and LiDAR depth for validation and test frames). Returns bytes downloaded."""
    date, fetched = drive[:10], 0
    prefix = f"{date}/{drive}_sync"
    for camera, side in (("image_02", "left"), ("image_03", "right")):
        target = out / side / f"{drive}_{frame}.jpg"
        if target.exists():
            continue
        name = f"{prefix}/{camera}/data/{frame}.png"
        image = Image.open(io.BytesIO(archive.read(name))).convert("RGB")
        fetched += archive.index[name].compress_size
        buffer = io.BytesIO()
        image.resize(SIZE, Image.LANCZOS).save(buffer, "JPEG", quality=95, subsampling=0)
        write_atomic(target, buffer.getvalue())
    target = out / "depth" / f"{drive}_{frame}.npz"
    if with_depth and not target.exists():
        name = f"{prefix}/velodyne_points/data/{frame}.bin"
        points = np.frombuffer(archive.read(name), np.float32).reshape(-1, 4)
        fetched += archive.index[name].compress_size
        row, col, z, x_velo = project_velodyne(points, *calibration)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, row=row, col=col, z=z, x_velo=x_velo)
        write_atomic(target, buffer.getvalue())
    return fetched


def prepare(out, limit=None, workers=16, splits=("train", "val", "test")):
    out = Path(out)
    split = {name: load_split(name) for name in splits}
    if limit:
        split = {name: evenly(frames, limit) for name, frames in split.items()}
    jobs = [(d, f, name != "train") for name, frames in split.items() for d, f in frames]
    drives = sorted({d for d, _, _ in jobs})
    dates = sorted({d[:10] for d in drives})

    start, fetched = time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        calibration = dict(zip(dates, pool.map(load_calibration, dates)))
        archives = open_drives(drives, pool)
        futures = [pool.submit(prepare_frame, archives[d], d, f, calibration[d[:10]], out, depth)
                   for d, f, depth in jobs]
        for done, future in enumerate(futures, 1):
            fetched += future.result()
            if done % 200 == 0 or done == len(futures):
                print(f"{done}/{len(futures)} frames, {fetched / 1e9:.2f} GB downloaded, "
                      f"{time.time() - start:.0f} s", flush=True)

    params = {date: camera_params(calibration[date][0]) for date in dates}
    write_atomic(out / "calibration.json", json.dumps(params, indent=1).encode())
    for name, frames in split.items():
        write_split(out, name, frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", help="folder for the cached subset")
    group.add_argument("--choose-frames", action="store_true", help="rebuild the lists in splits/")
    parser.add_argument("--limit", type=int, help="keep only this many frames per split")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.choose_frames:
        choose_frames()
    else:
        prepare(args.out, args.limit, args.workers)
