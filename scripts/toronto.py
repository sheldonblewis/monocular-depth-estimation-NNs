"""Download central Toronto from the City's open data and pack it for demo/.

    python scripts/toronto.py runs/toronto demo/data/city [--zoom 19]

Building outlines with heights and aerial photos: City of Toronto, Open Government Licence - Toronto.
Coordinates are metres from the centre: x east, y north.
"""
import argparse
import json
import math
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

GIS = "https://gis.toronto.ca/arcgis/rest/services"
WEST, SOUTH, EAST, NORTH = -79.3995, 43.6370, -79.3705, 43.6575
CN_TOWER = -79.38706, 43.64257
PIER_6 = -79.38005, 43.63974                                   # the building with the BeaverTails, modelled by hand in demo/pier6.js
HALF, EQUATOR = 20037508.342789244, 6378137.0


def mercator(lon, lat):
    return EQUATOR * math.radians(lon), EQUATOR * math.asinh(math.tan(math.radians(lat)))


CENTRE = mercator((WEST + EAST) / 2, (SOUTH + NORTH) / 2)
SHRINK = math.cos(math.radians((SOUTH + NORTH) / 2))          # Web Mercator metres to real metres
LOW, HIGH = ([SHRINK * (a - b) for a, b in zip(mercator(*p), CENTRE)] for p in ((WEST, SOUTH), (EAST, NORTH)))


def get(url, data=None, tries=6):
    for k in range(tries):
        try:
            return urllib.request.urlopen(url, data, timeout=200).read()
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(2 * k + 1)


def outlines(path):
    """Every building outline in the area, as the City publishes them."""
    if not path.exists():
        found = []
        while True:
            query = dict(where="1=1", geometry=f"{WEST},{SOUTH},{EAST},{NORTH}", geometryType="esriGeometryEnvelope", inSR=4326, outSR=3857,
                         outFields="OBJECTID,DERIVED_HEIGHT", returnGeometry="true", geometryPrecision=2, resultOffset=len(found),
                         resultRecordCount=1000, orderByFields="OBJECTID", f="json")
            page = json.loads(get(f"{GIS}/cot_geospatial3/MapServer/2/query", urllib.parse.urlencode(query).encode()))
            found += page["features"]
            print(len(found), "outlines", flush=True)
            if not page.get("exceededTransferLimit"):
                break
        path.write_text(json.dumps(found))
    return json.loads(path.read_text())


def photo(folder, zoom):
    """The aerial photo of the area, resampled so that its edges are the area's edges."""
    size = 2 * HALF / 2 ** zoom
    x0, x1 = (int((mercator(v, 0)[0] + HALF) / size) for v in (WEST, EAST))
    y0, y1 = (int((HALF - mercator(0, v)[1]) / size) for v in (NORTH, SOUTH))

    def tile(p):
        f = folder / f"{zoom}_{p[0]}_{p[1]}.jpg"
        if not f.exists() or f.stat().st_size < 500:
            f.write_bytes(get(f"{GIS}/basemap/cot_ortho/MapServer/tile/{zoom}/{p[1]}/{p[0]}"))
        return cv2.imread(str(f))
    with ThreadPoolExecutor(4) as pool:
        rows = [np.hstack(list(pool.map(tile, [(x, y) for x in range(x0, x1 + 1)]))) for y in range(y0, y1 + 1)]
    sheet = np.vstack(rows)
    left, top = ((mercator(WEST, 0)[0] + HALF) / size - x0) * 256, ((HALF - mercator(0, NORTH)[1]) / size - y0) * 256
    right, bottom = ((mercator(EAST, 0)[0] + HALF) / size - x0) * 256, ((HALF - mercator(0, SOUTH)[1]) / size - y0) * 256
    return sheet[round(top):round(bottom), round(left):round(right)]


def local(lon, lat):
    return [SHRINK * (a - b) for a, b in zip(mercator(lon, lat), CENTRE)]


def pier(buildings):
    """Centre of the outline at PIER_6, and the turn that points its long side south, towards the water."""
    ring = min((r for _, r in buildings), key=lambda r: np.linalg.norm(r.mean(0) - local(*PIER_6)))
    sides = np.roll(ring, -1, 0) - ring
    along = sides[np.linalg.norm(sides, axis=1).argmax()]
    along = along * -np.sign(along[1])
    return [*ring.mean(0).tolist(), math.atan2(along[0], -along[1])]


def simplify(ring, tolerance=0.25):
    """Drop points that barely change the outline, and the repeated last point."""
    r = cv2.approxPolyDP(ring.astype(np.float32)[:, None], tolerance, True)[:, 0]
    return r if len(r) >= 3 else None


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("raw"), a.add_argument("out"), a.add_argument("--zoom", type=int, default=19)
    a = a.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    (raw / "tiles").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    buildings, seen = [], set()
    for f in outlines(raw / "outlines.json"):
        height = f["attributes"]["DERIVED_HEIGHT"] or 0
        if height < 2:
            continue
        for ring in f["geometry"]["rings"]:
            r = SHRINK * (np.array(ring) - CENTRE)
            area = 0.5 * np.sum(r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1])
            if area > -4:                                      # holes turn the other way; slivers are skipped
                continue
            s = simplify(r[:-1])
            key = (round(height, 1), *np.round(r.mean(0), 1))
            if s is None or key in seen:
                continue
            seen.add(key)
            buildings.append((height, s))
    buildings.sort(key=lambda b: -b[0])
    # One flat file of floats: height, number of points, then the points.
    flat = np.concatenate([np.concatenate([[h, len(r)], r.ravel()]) for h, r in buildings]).astype("<f4")
    flat.tofile(out / "buildings.bin")
    picture = photo(raw / "tiles", a.zoom)
    h, w = picture.shape[:2]
    picture = cv2.resize(picture, (8192, 8192) if a.zoom > 17 else (4096, 4096), interpolation=cv2.INTER_AREA if a.zoom > 18 else cv2.INTER_CUBIC)
    cv2.imwrite(str(out / "ground.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 84])

    # Trees stand where the photo is green and no building stands.
    metre = cv2.resize(picture, (round(HIGH[0] - LOW[0]), round(HIGH[1] - LOW[1])), interpolation=cv2.INTER_AREA)
    built = np.zeros(metre.shape[:2], np.uint8)
    for _, r in buildings:
        cv2.fillPoly(built, [np.column_stack([r[:, 0] - LOW[0], HIGH[1] - r[:, 1]]).round().astype(np.int32)], 1)
    built = cv2.dilate(built, np.ones((5, 5)))
    hue, full, light = cv2.split(cv2.cvtColor(cv2.GaussianBlur(metre, (0, 0), 2), cv2.COLOR_BGR2HSV))
    b, g, r = cv2.split(metre.astype(np.float32))
    green = cv2.GaussianBlur(2 * g - r - b, (0, 0), 2.5)
    rough = cv2.GaussianBlur(np.abs(g - cv2.GaussianBlur(g, (0, 0), 2)), (0, 0), 3)
    good = (green > 14) & (light < 125) & (rough > 3) & (built == 0)
    trees, rng = [], np.random.default_rng(0)
    taken = np.zeros_like(built)
    rows, cols = np.nonzero(good)
    for k in rng.permutation(len(rows)):
        y, x = rows[k], cols[k]
        if not taken[y, x]:
            cv2.circle(taken, (int(x), int(y)), 5, 1, -1)
            trees.append((x + LOW[0], HIGH[1] - y))
    np.array(trees, "<f4").tofile(out / "trees.bin")
    (out / "city.json").write_text(json.dumps({"low": LOW, "high": HIGH, "tower": local(*CN_TOWER), "pier": pier(buildings)}))
    print(f"{len(buildings)} building parts, {sum(len(r) for _, r in buildings)} points, tallest {buildings[0][0]:.0f} m, photo {w}x{h}, {len(trees)} trees, "
          f"area {HIGH[0] - LOW[0]:.0f} x {HIGH[1] - LOW[1]:.0f} m")
