"""Pack the San Francisco video for demo/video.html: the Golden Gate Bridge, then Market Street to the Ferry Building.

    python scripts/flight_pack.py runs/gate runs/ferry demo/data/sf

Each folder needs depth.npz from video_depth.py with the KITTI weights and path.npz, from bridge_path.py for the bridge and flight_path.py for the street.
The street path has no scale of its own. The walls in it are matched to the building outlines, which gives its place, direction
and scale in metres.
The network's distances on the street are then multiplied by one number so that their median matches the map. Building outlines with heights: City and County of San Francisco, public domain.
Street coordinates are metres from CENTRE: x east, y north. Bridge coordinates are metres from the foot of the north tower:
x south along the bridge, y east.
"""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flight_path import depth_in

SOURCE = "https://data.sf.gov/resource/ynuv-fyni.json"
WEST, SOUTH, EAST, NORTH = -122.4040, 37.7890, -122.3880, 37.7990
CENTRE = -122.3960, 37.7940
METRES = 111320 * np.cos(np.radians(CENTRE[1])), 110990          # per degree
START, HEADING = (-75, -115), 45                                 # roughly where the street flight starts, and Market Street's direction in degrees
CLOCK = -122.39365, 37.79553                                     # the Ferry Building's tower
GATE, STREET = (30, 210), (130, 815)                             # frames shown from each video
FINE, EVERY, COLUMNS, ROWS = (256, 144), 2, 8, 16                # depth maps: size, video frames apart, layout on a sheet
NEAR, FAR, BASELINE = 6, 250, 0.532


def sky(frame, horizon, open_view=False):
    """Where a frame shows sky: smooth, bright, not red, above the horizon, and either reaching the top edge or plainly blue."""
    s = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    b, _, r = cv2.split(s.astype(np.float32))
    grey = cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1)
    edge = cv2.magnitude(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    rows = np.arange(360)[:, None]
    smooth = (edge < 14) & (s[..., :2].max(2) > 125) & (b > r - 4) & (rows < horizon * 360)
    n, label, stats, _ = cv2.connectedComponentsWithStats(smooth.astype(np.uint8), connectivity=4)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        _, top, _, _, area = stats[i]
        keep[i] = (top == 0 and area > 1500) or (area > 30 and (b - r)[label == i].mean() > 25)
    found = keep[label]
    if open_view:                                                # over open water any clear blue above the horizon is sky, also between cables
        found |= (b - r > 18) & (b > 120) & (rows < horizon * 360 - 4)
    found = cv2.dilate(found.astype(np.uint8), np.ones((3, 3), np.uint8)) * (rows < horizon * 360)
    return cv2.resize(found.astype(np.float32), FINE, interpolation=cv2.INTER_AREA) > 0.5


def coded(folder, video, span, focal, ups, scale=1, open_view=False):
    """Depth maps of the frames shown, as bytes on a log scale. Sky is set to the far end."""
    disparity, film, maps = np.load(folder / "depth.npz")["disparity"], cv2.VideoCapture(str(folder / video)), []
    for n in range(span[1]):
        film.grab()
        if n < span[0] or (n - span[0]) % EVERY:
            continue
        codes = np.log(scale * focal * BASELINE / np.maximum(disparity[n].astype(np.float32), 1e-5) / NEAR) / np.log(FAR / NEAR)
        codes = cv2.resize((255 * codes.clip(0, 1)).round().astype(np.uint8), FINE, interpolation=cv2.INTER_AREA)
        up = ups(n)                                              # world up in the camera's axes: x right, y down, z ahead
        horizon = 0.5 - focal * up[2] / up[1] * 16 / 9
        codes[sky(film.retrieve()[1], horizon, open_view)] = 255
        maps.append(codes)
    return maps


def outlines(path):
    """Buildings as (height, ring), tallest first, fetched once."""
    if not path.exists():
        corners = [(WEST, SOUTH), (EAST, SOUTH), (EAST, NORTH), (WEST, NORTH), (WEST, SOUTH)]
        area = ",".join(f"{x} {y}" for x, y in corners)
        query = {"$select": "shape,hgt_median_m", "$limit": 5000, "$where": f"intersects(shape,'POLYGON(({area}))')"}
        path.write_bytes(urllib.request.urlopen(f"{SOURCE}?{urllib.parse.urlencode(query)}", timeout=200).read())
    found = []
    for b in json.loads(path.read_text()):
        height = float(b.get("hgt_median_m") or 0)
        for polygon in b["shape"]["coordinates"]:
            ring = ((np.array(polygon[0]) - CENTRE) * METRES).astype(np.float32)
            ring = cv2.approxPolyDP(ring[:-1, None], 0.25, True)[:, 0]
            if height >= 2 and len(ring) >= 3:
                found.append((height, ring))
    return sorted(found, key=lambda b: -b[0])


def level(points, places, turns):
    """Axes forward, left and up from the road: the flat surface that holds the most points with few below it. Also its height."""
    rng, up0, best = np.random.default_rng(0), -turns.mean(0)[1], (-np.inf,)
    for _ in range(20000):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        u = np.cross(b - a, c - a)
        size = np.linalg.norm(u)
        if size < 1e-6:
            continue
        u *= np.sign(u @ up0) / size
        if u @ up0 < 0.6:
            continue
        rise = points @ u - a @ u
        score = (np.abs(rise) < 0.3).sum() - 3 * (rise < -1).sum()
        if score > best[0]:
            best = score, u, a @ u
    _, u, height = best
    for _ in range(5):                                           # least squares on the points of the road
        road = points[np.abs(points @ u - height) < 0.4]
        n = np.linalg.svd(road - road.mean(0), full_matrices=False)[2][2]
        u = n * np.sign(n @ up0)
        height = road.mean(0) @ u
    print(f"road: {len(road)} points, cameras {np.ptp(places @ u):.1f} apart in height")
    ahead = places[len(places) // 2] - places[0]
    f = ahead - u * (ahead @ u)
    f /= np.linalg.norm(f)
    return np.stack([f, np.cross(u, f), u]), height


def descend(cost, start, steps, rounds=400):
    """Nelder-Mead."""
    s = np.array([start] + [start + d for d in np.diag(steps)])
    v = np.array([cost(x) for x in s])
    for _ in range(rounds):
        order = v.argsort()
        s, v = s[order], v[order]
        middle = s[:-1].mean(0)
        for k in (1, 2, -0.5):
            x = middle + k * (middle - s[-1])
            if (c := cost(x)) < (v[-2] if k == 1 else v[-1]):
                s[-1], v[-1] = x, c
                if k == 1 and c >= v[0]:
                    break
            elif k != 1:
                continue
        if v[-1] > v[-2] and v[-1] == v.max():
            s[1:] = (s[1:] + s[0]) / 2
            v[1:] = [cost(x) for x in s[1:]]
    return v.min(), s[v.argmin()]


def place(fit, p):
    a, k, x, y = fit
    return np.stack([k * (np.cos(a) * p[:, 0] - np.sin(a) * p[:, 1]) + x, k * (np.sin(a) * p[:, 0] + np.cos(a) * p[:, 1]) + y], 1)


def match(walls, buildings, grain=2):
    """Turn, scale and shift that put the walls on the building outlines. Returns the mean miss, at most 4 m a point, and the fit."""
    drawn = np.zeros((2400, 3200), np.uint8)
    for height, ring in buildings:
        if height > 6:
            cv2.polylines(drawn, [np.column_stack([ring[:, 0] + 800, 600 - ring[:, 1]]).__mul__(grain).round().astype(np.int32)], True, 1)
    away = cv2.distanceTransform(1 - drawn, cv2.DIST_L2, 5) / grain

    def miss(fit, points):
        if not 0.3 < fit[1] < 3:
            return 4
        q = place(fit, points)
        i, j = ((600 - q[:, 1]) * grain).round().astype(int), ((q[:, 0] + 800) * grain).round().astype(int)
        inside = (i >= 0) & (j >= 0) & (i < away.shape[0]) & (j < away.shape[1])
        return (np.minimum(away[i[inside], j[inside]], 4).sum() + 4 * (~inside).sum()) / len(q)
    few, tries = walls[::4], []
    along = np.array([np.cos(np.radians(HEADING)), np.sin(np.radians(HEADING))])
    for a in np.radians(HEADING + np.arange(-8, 9, 2)):
        for k in np.geomspace(0.35, 2.8, 50):
            for far in range(-200, 201, 6):
                for off in range(-24, 25, 6):
                    fit = np.array([a, k, *(np.array(START) + far * along + off * along[::-1] * (-1, 1))])
                    tries.append((miss(fit, few), tuple(fit)))
    return min((descend(lambda f: miss(f, walls), np.array(f), [0.02, 0.03, 4, 4]) for _, f in sorted(tries)[:60]), key=lambda r: r[0])


def streets(buildings, low, high):
    """A plain picture of the ground: asphalt, with paving around the blocks."""
    size = [round(2 * (b - a)) for a, b in zip(low, high)]
    built = np.zeros(size[::-1], np.uint8)
    for _, ring in buildings:
        cv2.fillPoly(built, [np.column_stack([ring[:, 0] - low[0], high[1] - ring[:, 1]]).__mul__(2).round().astype(np.int32)], 255)
    disc = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    block = cv2.dilate(cv2.morphologyEx(built, cv2.MORPH_CLOSE, disc(17)), disc(15))
    noise = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 1, built.shape).astype(np.float32), (0, 0), 3) * 22
    ground = np.where(block > 0, 150, 74) + noise
    kerb = cv2.morphologyEx(block, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    ground[kerb] = 178
    return cv2.cvtColor(ground.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def report(true, seen):
    error = np.abs(seen - true) / true
    for lo, hi in ((2, 25), (25, 50), (50, 100), (100, 250), (2, 250)):
        g = (true >= lo) & (true < hi)
        print(f"   {lo}-{hi} m: {g.sum()} points, median error {100 * np.median(error[g]):.0f}%, network / path {np.median(seen[g] / true[g]):.2f}")


PAGE = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])               # x east, y north, z up to the page's x, y up, z south
FLIP = np.array([[1], [-1], [-1]])                               # the page's cameras look down -z


if __name__ == "__main__":
    gate, street, out = map(Path, sys.argv[1:4])
    (out / "city").mkdir(parents=True, exist_ok=True)

    # The bridge. Its path is already in metres. Along the bridge becomes the page's -z.
    g = np.load(gate / "path.npz")
    g_turns, g_focal = [cv2.Rodrigues(r)[0] for r in g["rot"]], float(g["focal"])
    turn = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])         # facing south: west is to the right
    keys = range(GATE[0], GATE[1])
    shots = [{"scene": "gate", "start": 0, "end": (GATE[1] - GATE[0]) / 25, "apart": 1 / 25, "focal": g_focal, "metres": False,
              "position": (g["C"][GATE[0]:GATE[1]] @ turn.T).round(3).tolist(),
              "rotation": [(turn @ (g_turns[k] * FLIP).T).ravel().round(6).tolist() for k in keys]}]
    maps = coded(gate, "source.mp4", GATE, g_focal, lambda n: g_turns[n][:, 2], open_view=True)
    times = [k * EVERY / 25 for k in range(len(maps))]
    (out / "headland.json").write_text(json.dumps((g["points"] @ turn.T).round(1).tolist()))

    # The street.
    p, disparity = np.load(street / "path.npz"), np.load(street / "depth.npz")["disparity"].astype(np.float32)
    cameras, X, obs, focal, step = p["cameras"], p["points"], p["observations"], float(p["focal"]), int(p["step"])
    turns = np.array([cv2.Rodrigues(c[:3])[0] for c in cameras])
    places = np.array([-r.T @ c[3:] for r, c in zip(turns, cameras)])
    ci, pi = obs[:, 0].astype(int), obs[:, 1].astype(int)
    w, h = p["size"]
    u, v = ((obs[:, 2] / w + 0.5) * disparity.shape[2]).astype(int), ((obs[:, 3] / h + 0.5) * disparity.shape[1]).astype(int)
    seen = focal * BASELINE / disparity[ci * step, v.clip(0, disparity.shape[1] - 1), u.clip(0, disparity.shape[2] - 1)]
    z = depth_in(cameras[ci], X[pi])
    rough = float(np.median(seen / z))                           # brings the path to about 1 unit = 1 m
    reach = np.array([np.linalg.norm(places - x, axis=1).min() for x in X]) * rough
    good = (reach < 80) & (np.bincount(pi, minlength=len(X)) >= 4)
    F, ground = level(X[good] * rough, places * rough, turns)
    points, path = X[good] * rough @ F.T, places * rough @ F.T
    buildings = outlines(street / "buildings.json")
    miss, fit = match(points[points[:, 2] > ground + 8], buildings)
    metres = rough * fit[1]
    print(f"walls miss the outlines by {miss:.2f} m on average, {metres:.2f} m per path unit, fit {fit.round(3)}")
    true = z * metres
    scale = 1 / np.median((seen / true)[(true > 2) & (true < 250)])
    print(f"the network reads {1 / scale:.2f} of the true distance. Scaled by {scale:.2f}:")
    report(true, seen * scale)
    np.savez(street / "fit.npz", fit=fit, points=np.column_stack([place(fit, points), (points[:, 2] - ground) * fit[1]]), path=place(fit, path))
    c, s = np.cos(fit[0]), np.sin(fit[0])
    position = np.column_stack([place(fit, path), (path[:, 2] - ground) * fit[1]]) @ PAGE.T
    page = PAGE @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ F
    rotation = [(page @ (r * FLIP).T).ravel().round(6).tolist() for r in turns]
    begin = shots[0]["end"]
    shots.append({"scene": "city", "start": begin, "end": begin + (STREET[1] - STREET[0]) / 30, "apart": step / 30, "skip": STREET[0] / 30, "focal": focal,
                  "metres": True, "scale": round(float(scale), 3), "position": position.round(3).tolist(), "rotation": rotation})
    more = coded(street, "clip.mp4", STREET, focal, lambda n: turns[min(round(n / step), len(turns) - 1)] @ F[2], scale)
    times += [begin + k * EVERY / 30 for k in range(len(more))]
    maps += more

    each, sheets = COLUMNS * ROWS, 0
    for k in range(0, len(maps), each):
        sheet = np.zeros((ROWS * FINE[1], COLUMNS * FINE[0]), np.uint8)
        for i, m in enumerate(maps[k:k + each]):
            y, x = i // COLUMNS * FINE[1], i % COLUMNS * FINE[0]
            sheet[y:y + FINE[1], x:x + FINE[0]] = m
        cv2.imwrite(str(out / f"depth{sheets}.webp"), sheet, [cv2.IMWRITE_WEBP_QUALITY, 90])
        sheets += 1
    (out / "flight.json").write_text(json.dumps({"aspect": 16 / 9, "columns": COLUMNS, "rows": ROWS, "sheets": sheets, "times": np.round(times, 4).tolist(), "shots": shots}))

    low, high, clock = [((np.array(q) - CENTRE) * METRES).tolist() for q in ((WEST, SOUTH), (EAST, NORTH), CLOCK)]
    np.concatenate([np.concatenate([[t, len(r)], r.ravel()]) for t, r in buildings]).astype("<f4").tofile(out / "city/buildings.bin")
    (out / "city/trees.bin").write_bytes(b"")
    cv2.imwrite(str(out / "city/ground.jpg"), cv2.resize(streets(buildings, low, high), (4096, 3200)), [cv2.IMWRITE_JPEG_QUALITY, 86])
    out_to_sea = np.radians(HEADING)                              # the Ferry Building faces up Market Street, and the bay is behind it
    shore = (np.array(clock) + 12 * np.array([np.cos(out_to_sea), np.sin(out_to_sea)])).tolist()
    (out / "city/city.json").write_text(json.dumps({"low": low, "high": high, "tower": None, "clock": [*clock, out_to_sea + np.pi], "bay": [*shore, out_to_sea]}))
    print(f"{len(buildings)} buildings, {len(maps)} depth maps, street flight {np.linalg.norm(np.diff(position, axis=0), axis=1).sum():.0f} m, {position[:, 1].min():.0f} to {position[:, 1].max():.0f} m up")
