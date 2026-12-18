"""Recover the camera's path in a drone video of the Golden Gate Bridge from the bridge's known size.

    python scripts/bridge_path.py runs/gate/source.mp4 runs/gate/path.npz

Axes are metres from the foot of the north tower: x south along the bridge, y east, z up from the water.
Points on the two towers were picked by hand in frame 200. The towers are 1280 m apart and 227 m tall, with legs 27.4 m apart.
Writes the camera of every frame, the focal length, and points on the headland below.
"""
import sys

import cv2
import numpy as np

W, H, PICKED = 2560, 1440, 200
SPAN, TOP, ROAD, HALF = 1280, 227, 75, 13.7
# Place on the bridge, pixel in the picked frame, and how far off the pick may be in pixels.
KNOWN = [((0, -HALF, TOP), (663, 340), 1), ((0, HALF, TOP), (784, 340), 1), ((SPAN, -HALF, TOP), (1636, 534), 1), ((SPAN, HALF, TOP), (1670, 534), 1),
         ((SPAN, HALF, ROAD), (1666, 724), 2), ((0, HALF, ROAD), (792, 1046), 6)]
# The lower edge of each cross strut on the north and the south tower. Their heights are the same on both and are solved for.
STRUTS = [((720, 394), (1652, 548)), ((720, 546), (1652, 588)), ((720, 712), (1653, 631)), ((718, 904), (1652, 682))]
EAST = np.array([1, -1, 1])                                      # KNOWN counts the second axis to the west
CENTRE = np.array([W / 2, H / 2])


def picked_pose():
    """Focal length, rotation and translation of the picked frame, from the bridge."""
    pixels = np.array([k[1] for k in KNOWN] + [s[0] for s in STRUTS] + [s[1] for s in STRUTS], float)
    slack = np.array([k[2] for k in KNOWN] + [2] * 8)[:, None]

    def miss(p):
        places = [np.array(k[0]) * EAST for k in KNOWN] + [(0, 0, h) for h in p[7:] * 100] + [(SPAN, 0, h) for h in p[7:] * 100]
        c = np.array(places, float) @ cv2.Rodrigues(p[1:4])[0].T + p[4:7] * 1000
        return ((c[:, :2] / c[:, 2:] * p[0] * 1000 + CENTRE - pixels) / slack).ravel()

    def descend(p):
        damp, r = 1e-2, miss(p)
        for _ in range(300):
            J = np.stack([(miss(p + d) - r) / 1e-6 for d in np.eye(len(p)) * 1e-6], 1)
            A = J.T @ J
            q = p - np.linalg.solve(A + damp * np.diag(np.diag(A) + 1e-9), J.T @ r)
            r2 = miss(q)
            if r2 @ r2 < r @ r:
                p, r, damp = q, r2, damp / 3
            else:
                damp *= 3
        return r @ r, p
    tries = []
    for focal in (1.7, 1.9, 2.2):                                # thousands of pixels
        for yaw in np.radians(np.arange(-60, 61, 15)):           # looking south, turned towards the east
            look = np.array([np.cos(yaw), np.sin(yaw), -0.05])
            look /= np.linalg.norm(look)
            right = np.cross(look, (0, 0, 1))
            right /= np.linalg.norm(right)
            R = np.stack([right, np.cross(look, right), look])
            place = np.array([0, 0, 200.0]) - 600 * look + 150 * right
            tries.append(descend(np.r_[focal, cv2.Rodrigues(R)[0][:, 0], -R @ place / 1000, 2.05, 1.7, 1.4, 1.0]))
    cost, p = min(tries, key=lambda t: t[0])
    print(f"picked frame: focal {p[0] * 1000 / W:.3f} of the width, struts at {(p[7:] * 100).round()} m, squared miss {cost:.0f}")
    return p[0] * 1000, cv2.Rodrigues(p[1:4])[0], p[4:7] * 1000


def follow(grey, points, a, b):
    """Track points from frame a to frame b. A point that is lost is nan from then on."""
    step, q, ok, found = (1 if b > a else -1), points.astype(np.float32)[:, None], np.ones(len(points), bool), {a: points}
    for i in range(a, b, step):
        there, s, _ = cv2.calcOpticalFlowPyrLK(grey[i], grey[i + step], q, None, winSize=(25, 25), maxLevel=4)
        back, s2, _ = cv2.calcOpticalFlowPyrLK(grey[i + step], grey[i], there, None, winSize=(25, 25), maxLevel=4)
        ok &= (s & s2)[:, 0].astype(bool) & (np.abs(back - q).max((1, 2)) < 0.5)
        q = there
        found[i + step] = np.where(ok[:, None], q[:, 0], np.nan)
    return found


def corners(image, x, y, w, h, count, apart=8):
    mask = np.zeros_like(image)
    mask[y:y + h, x:x + w] = 255
    return cv2.goodFeaturesToTrack(image, count, 0.01, apart, mask=mask)[:, 0]


if __name__ == "__main__":
    video, grey = cv2.VideoCapture(sys.argv[1]), []
    while video.grab():
        grey.append(cv2.cvtColor(video.retrieve()[1], cv2.COLOR_BGR2GRAY))
    focal, R0, t0 = picked_pose()
    C0, N = -R0.T @ t0, len(grey)
    rays = lambda u: np.column_stack([(u - CENTRE) / focal, np.ones(len(u))])

    def on_tower(u, south):
        d = rays(u) @ R0
        return C0 + d * ((south - C0[0]) / d[:, 0])[:, None]
    # Points on both towers, and far ones that fix the camera's direction.
    near, far_tower = corners(grey[PICKED], 640, 335, 165, 600, 120), corners(grey[PICKED], 1622, 530, 55, 150, 40, 5)
    distant = np.concatenate([corners(grey[PICKED], *box, 60) for box in ((1000, 540, 560, 90), (60, 560, 500, 80), (1900, 560, 640, 70))])
    d = rays(distant) @ R0
    X = np.concatenate([on_tower(near, 0), on_tower(far_tower, SPAN), C0 + 9000 * d / np.linalg.norm(d, axis=1)[:, None]])
    start = np.concatenate([near, far_tower, distant])
    tracks = {**follow(grey, start, PICKED, 0), **follow(grey, start, PICKED, N - 1)}
    uv = np.stack([tracks[i] for i in range(N)])

    # Every frame's rotation, and a position that is a smooth curve in time.
    T, degree = (np.arange(N) - N / 2) / (N / 2), 5
    B, rot, curve = np.stack([T ** k for k in range(degree + 1)], 1), np.tile(cv2.Rodrigues(R0)[0][:, 0], (N, 1)), np.zeros((degree + 1, 3))
    curve[0] = C0

    def miss(i, r, C):
        q = (X - C) @ cv2.Rodrigues(r)[0].T
        e = q[:, :2] / q[:, 2:] * focal + CENTRE - uv[i]
        return np.where(np.isfinite(e[:, :1]), e, 0)
    for _ in range(40):
        size = 3 * (degree + 1)
        A, b, kept, off = np.zeros((size, size)), np.zeros(size), [], []
        for i in range(N):
            C = B[i] @ curve
            e = miss(i, rot[i], C)
            w, e0 = np.repeat(1 / np.maximum(1, np.linalg.norm(e, axis=1) / 1.5), 2), e.ravel()
            off.append(np.median(np.linalg.norm(e, axis=1)[e.any(1)]))
            Jr = np.stack([(miss(i, rot[i] + q, C).ravel() - e0) / 1e-5 for q in np.eye(3) * 1e-5], 1)
            Jc = np.stack([(miss(i, rot[i], C + q).ravel() - e0) / 1e-2 for q in np.eye(3) * 1e-2], 1)
            Hr, K, g, Z = np.linalg.inv(Jr.T @ (Jr * w[:, None])), Jr.T @ (Jc * w[:, None]), Jr.T @ (e0 * w), np.kron(B[i], np.eye(3))
            A += Z.T @ (Jc.T @ (Jc * w[:, None]) - K.T @ Hr @ K) @ Z
            b += Z.T @ (Jc.T @ (e0 * w) - K.T @ Hr @ g)
            kept.append((Hr, K, g, Z))
        step = -np.linalg.solve(A + 1e-6 * np.eye(size), b)
        curve += step.reshape(-1, 3)
        for i, (Hr, K, g, Z) in enumerate(kept):
            rot[i] -= Hr @ (g + K @ Z @ step)
        if np.abs(step).max() < 1e-3:
            break
    C, turns = B @ curve, [cv2.Rodrigues(r)[0] for r in rot]
    print(f"{N} frames, median miss {np.median(off):.2f} px, worst frame {np.max(off):.2f} px, speed {np.linalg.norm(C[-1] - C[0]) / (N - 1) * 25:.1f} m/s")

    # The headland: points followed over 60 frames either way and placed where their rays meet.
    points = []
    for middle in (30, 110, 190):
        q = corners(grey[middle], 0, 300, W, H - 301, 2500, 10)
        a, z = max(0, middle - 60), min(N - 1, middle + 60)
        seen, frames = {**follow(grey, q, middle, a), **follow(grey, q, middle, z)}, range(a, z + 1, 12)
        for k in range(len(q)):
            views = [(i, seen[i][k]) for i in frames if np.isfinite(seen[i][k][0])]
            if len(views) < 6:
                continue
            M = []
            for i, u in views:
                ray = np.r_[(u - CENTRE) / focal, 1] @ turns[i]
                M.append(np.eye(3) - np.outer(ray, ray) / (ray @ ray))
            x = np.linalg.lstsq(sum(M), sum(m @ C[i] for m, (i, _) in zip(M, views)), rcond=None)[0]
            behind = [turns[i] @ (x - C[i]) for i, _ in views]
            off = [np.linalg.norm(h[:2] / h[2] * focal + CENTRE - u) if h[2] > 0 else 99 for h, (_, u) in zip(behind, views)]
            if np.median(off) < 2 and np.linalg.eigvalsh(sum(M))[0] > 0.004:
                points.append(x)
    points = np.array(points)
    print(f"{len(points)} points on the headland, {np.percentile(points[:, 2], 10):.0f} to {np.percentile(points[:, 2], 99):.0f} m high")
    np.savez(sys.argv[2], rot=rot, C=C, focal=focal / W, points=points)
