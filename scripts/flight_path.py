"""Recover the camera's path, its focal length and sparse 3D points from a video (structure from motion).

    python scripts/flight_path.py runs/flight/clip.mp4 runs/flight/path.npz [FOCAL/WIDTH DISTORTION]
"""
import sys

import cv2
import numpy as np
import torch

from torch.func import jacfwd, vmap

STEP, CORNERS = 6, 2500                     # frames between keyframes, features kept alive


def read(path):
    video, frames = cv2.VideoCapture(path), []
    while True:
        ok, frame = video.read()
        if not ok:
            return frames, video.get(cv2.CAP_PROP_FPS)
        frames.append(frame)


def track(frames):
    """Follow corners through every frame. Returns observations at keyframes: camera, track, x, y."""
    grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    lk = dict(winSize=(21, 21), maxLevel=3)
    points, ids, fresh, seen = np.zeros((0, 1, 2), np.float32), np.zeros(0, int), 0, []
    for k, image in enumerate(grey):
        if k:
            there, ok, _ = cv2.calcOpticalFlowPyrLK(grey[k - 1], image, points, None, **lk)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(image, grey[k - 1], there, None, **lk)
            h, w = image.shape
            good = (ok & ok2)[:, 0].astype(bool) & (np.abs(back - points).max((1, 2)) < 0.3)
            good &= (there[:, 0] > 4).all(1) & (there[:, 0] < (w - 5, h - 5)).all(1)
            points, ids = there[good], ids[good]
        if k % STEP == 0:
            mask = np.full(image.shape, 255, np.uint8)
            for x, y in points[:, 0].astype(int):
                cv2.circle(mask, (int(x), int(y)), 12, 0, -1)
            new = cv2.goodFeaturesToTrack(image, max(1, CORNERS - len(points)), 0.005, 12, mask=mask)
            if new is not None:
                points = np.concatenate([points, new])
                ids = np.concatenate([ids, np.arange(fresh, fresh + len(new))])
                fresh += len(new)
            seen.append(np.column_stack([np.full(len(ids), k // STEP), ids, points[:, 0]]))
    return np.concatenate(seen)


def project(camera, lens, point):
    """Pixel offset from the image centre. camera = rotation vector, translation. lens = focal length, distortion."""
    r, t = camera[:3], camera[3:]
    a = torch.sqrt((r * r).sum() + 1e-18)
    k = r / a
    p = point * torch.cos(a) + torch.linalg.cross(k, point) * torch.sin(a) + k * (k @ point) * (1 - torch.cos(a)) + t
    q = p[:2] / p[2]
    return lens[0] * 1000 * q * (1 + lens[1] * (q * q).sum())


JACOBIAN = vmap(jacfwd(lambda c, f, x: project(c, f, x), argnums=(0, 1, 2)), in_dims=(0, None, 0))
PROJECT = vmap(project, in_dims=(0, None, 0))


def bundle(cameras, lens, points, ci, pi, xy, rounds=30, free=True, huber=1.0):
    """Levenberg-Marquardt over all cameras, points and the lens. The first camera stays fixed."""
    C, X = torch.tensor(cameras, dtype=torch.float64), torch.tensor(points, dtype=torch.float64)
    f, uv = torch.tensor(lens, dtype=torch.float64), torch.tensor(xy, dtype=torch.float64)
    ci, pi = torch.tensor(ci), torch.tensor(pi)
    n, m, damp = len(C), len(X), 1e-3

    def cost(C, f, X):
        e = (PROJECT(C[ci], f, X[pi]) - uv).norm(dim=1)
        return torch.where(e < huber, 0.5 * e ** 2, huber * (e - 0.5 * huber)).sum()
    now = cost(C, f, X)
    for _ in range(rounds):
        r = PROJECT(C[ci], f, X[pi]) - uv
        w = torch.clamp(huber / r.norm(dim=1).clamp(min=1e-9), max=1)
        jc, jf, jx = JACOBIAN(C[ci], f, X[pi])
        size = 6 * n + 2
        A, b = torch.zeros(size, size, dtype=torch.float64), torch.zeros(size, dtype=torch.float64)
        jcam = torch.cat([jc, jf], 2)                        # 6 camera columns and 2 for the lens
        cols = torch.cat([6 * ci[:, None] + torch.arange(6), (6 * n + torch.arange(2)).expand(len(ci), 2)], 1)
        H = torch.einsum("o,oki,okj->oij", w, jcam, jcam)
        A.index_put_((cols[:, :, None].expand(-1, 8, 8), cols[:, None].expand(-1, 8, 8)), H, accumulate=True)
        b.index_put_((cols,), torch.einsum("o,oki,ok->oi", w, jcam, r), accumulate=True)
        V = torch.zeros(m, 3, 3, dtype=torch.float64).index_add_(0, pi, torch.einsum("o,oki,okj->oij", w, jx, jx))
        g = torch.zeros(m, 3, dtype=torch.float64).index_add_(0, pi, torch.einsum("o,oki,ok->oi", w, jx, r))
        W = torch.zeros(m, size, 3, dtype=torch.float64)
        W.index_put_((pi[:, None].expand(-1, 8), cols), torch.einsum("o,oki,okj->oij", w, jcam, jx), accumulate=True)
        for _ in range(8):
            Vi = torch.linalg.inv(V + damp * torch.diag_embed(torch.diagonal(V, dim1=1, dim2=2)) + 1e-9 * torch.eye(3))
            WV = W @ Vi
            S = A + damp * torch.diag(torch.diag(A)) - torch.einsum("mik,mjk->ij", WV, W)
            s = b - torch.einsum("mik,mk->i", WV, g)
            keep = torch.arange(6, size if free else size - 2)
            step = torch.zeros(size, dtype=torch.float64)
            step[keep] = -torch.linalg.solve(S[keep][:, keep] + 1e-9 * torch.eye(len(keep)), s[keep])
            dx = -(Vi @ (g + torch.einsum("mik,i->mk", W, step))[..., None])[..., 0]
            C2, f2, X2 = C + step[:-2].view(n, 6), f + step[-2:], X + dx
            then = cost(C2, f2, X2)
            if then < now:
                break
            damp *= 4
        else:
            break
        done, C, f, X, now, damp = (now - then) / now < 1e-5, C2, f2, X2, then, damp / 3
        if done:
            break
    error = (PROJECT(C[ci], f, X[pi]) - uv).norm(dim=1)
    return C.numpy(), f.numpy(), X.numpy(), error.numpy()


def straighten(xy, lens):
    """Remove the lens distortion from pixel offsets."""
    q = p = xy / (lens[0] * 1000)
    for _ in range(8):
        q = p / (1 + lens[1] * (q * q).sum(-1, keepdims=True))
    return q * lens[0] * 1000


def depth_in(cameras, points):
    """Depth of points[i] in cameras[i]."""
    R = np.stack([cv2.Rodrigues(c[:3])[0] for c in cameras])
    return np.einsum("ni,ni->n", R[:, 2], points) + cameras[:, 5]


def solve(seen, lens, keys):
    """Two-view start, then one camera at a time, then everything together."""
    by_camera = [dict(zip(s[:, 1].astype(int), s[:, 2:])) for s in (seen[seen[:, 0] == k] for k in range(keys))]
    K, focal = (lambda f: np.diag([f, f, 1.0])), lens[0] * 1000
    # The second view is the first one with enough parallax.
    for second in range(2, keys):
        both = sorted(by_camera[0].keys() & by_camera[second].keys())
        a, b = (np.array([by_camera[k][i] for i in both]) for k in (0, second))
        if np.median(np.linalg.norm(a - b, axis=1)) > 60 or len(both) < 250:
            break
    a, b = straighten(a, lens), straighten(b, lens)
    E, mask = cv2.findEssentialMat(a, b, K(focal), cv2.RANSAC, 0.999, 1.0)
    _, R, t, mask, X = cv2.recoverPose(E, a, b, K(focal), distanceThresh=1e4, mask=mask)
    X, good = (X[:3] / X[3]).T, mask[:, 0] > 0
    cameras = {0: np.zeros(6), second: np.concatenate([cv2.Rodrigues(R)[0][:, 0], t[:, 0]])}
    points = {i: x for i, x, g in zip(both, X, good) if g}
    print(f"start: keyframes 0 and {second}, {len(points)} points", flush=True)

    def refine(rounds, limit):
        nonlocal lens, focal
        order, names = sorted(cameras), sorted(points)
        where, number = {k: j for j, k in enumerate(order)}, {i: j for j, i in enumerate(names)}
        rows = [(where[k], number[i], *by_camera[k][i]) for k in order for i in by_camera[k] if i in number]
        ci, pi, xy = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2:] for r in rows])
        C, lens, P, e = bundle(np.array([cameras[k] for k in order]), lens, np.array([points[i] for i in names]),
                                ci, pi, xy, rounds, free=len(order) >= min(24, keys))
        focal = lens[0] * 1000
        bad = (e > limit) | (depth_in(C[ci], P[pi]) < 1e-3)
        for k, i in {(order[c], names[p]) for c, p in zip(ci[bad], pi[bad])}:
            by_camera[k].pop(i)
        left = np.bincount(pi[~bad], minlength=len(names))
        cameras.update(zip(order, C))
        points.clear()
        points.update({i: x for i, x, c in zip(names, P, left) if c >= 2})
        return e[~bad]

    refine(20, 4)
    while len(cameras) < keys:
        k = max((k for k in range(keys) if k not in cameras), key=lambda k: len(by_camera[k].keys() & points.keys()))
        both = sorted(by_camera[k].keys() & points.keys())
        known = np.array([points[i] for i in both])
        xy = straighten(np.array([by_camera[k][i] for i in both]), lens)
        ok, r, t, _ = cv2.solvePnPRansac(known, xy, K(focal), None, iterationsCount=1000, reprojectionError=3.0,
                                         flags=cv2.SOLVEPNP_SQPNP)
        off = np.linalg.norm(cv2.projectPoints(known, r, t, K(focal), None)[0][:, 0] - xy, axis=1)
        if not ok or np.median(off) > 8:
            raise SystemExit(f"keyframe {k} could not be placed: median error {np.median(off):.1f} px")
        cameras[k] = np.concatenate([r.ravel(), t.ravel()])
        for j in (j for gap in (24, 16, 10, 6) for j in (k - gap, k + gap) if j in cameras):     # new points, widest views first
            new = sorted((by_camera[j].keys() & by_camera[k].keys()) - points.keys())
            if not new:
                continue
            a, b = (straighten(np.array([by_camera[c][i] for i in new]), lens) for c in (j, k))
            P = [K(focal) @ np.column_stack([cv2.Rodrigues(cameras[c][:3])[0], cameras[c][3:]]) for c in (j, k)]
            X = cv2.triangulatePoints(*P, a.T, b.T)
            X = (X[:3] / X[3]).T
            centre = [-cv2.Rodrigues(cameras[c][:3])[0].T @ cameras[c][3:] for c in (j, k)]
            u, v = ((X - c) / np.linalg.norm(X - c, axis=1, keepdims=True) for c in centre)
            wide = (u * v).sum(1) < np.cos(np.radians(1.0))
            front = np.all([depth_in(np.repeat(cameras[c][None], len(X), 0), X) > 0 for c in (j, k)], 0)
            fit = np.all([np.linalg.norm((lambda p: p[:, :2] / p[:, 2:])(np.column_stack([X, np.ones(len(X))]) @ q.T) - z,
                                         axis=1) < 1.5 for q, z in zip(P, (a, b))], 0)
            for i, x, g in zip(new, X, wide & front & fit):
                if g:
                    points[i] = x
        refine(15, 4)
        if len(cameras) % 8 == 0:
            e = refine(30, 4)
            print(f"{len(cameras)} cameras, {len(points)} points, focal {focal:.0f}, distortion {lens[1]:.3f}, error {np.median(e):.2f} px", flush=True)
    for limit in (3, 2, 1.5):
        e = refine(40, limit)
    used = [len(by_camera[k].keys() & points.keys()) for k in range(keys)]
    if min(used) < 100:
        raise SystemExit(f"keyframe {int(np.argmin(used))} is held by only {min(used)} points")
    print(f"final: {len(points)} points, at least {min(used)} per keyframe, focal {focal:.1f} px, median error {np.median(e):.2f} px")
    return np.array([cameras[k] for k in range(keys)]), lens, points, by_camera


if __name__ == "__main__":
    frames, rate = read(sys.argv[1])
    h, w = frames[0].shape[:2]
    seen = track(frames)
    seen[:, 2:] -= (w / 2, h / 2)
    keys = int(seen[:, 0].max()) + 1
    print(f"{len(frames)} frames, {keys} keyframes, {len(np.unique(seen[:, 1]))} tracks", flush=True)
    start = [float(x) for x in sys.argv[3:5]] or [0.8, 0.06]      # focal length / width, distortion
    cameras, lens, points, views = solve(seen, np.array([start[0] * w / 1000, start[1]]), keys)
    ids = np.array(sorted(points))
    X = np.array([points[i] for i in ids])
    number = {i: j for j, i in enumerate(ids)}
    obs = np.array([(k, number[i], *views[k][i]) for k in range(keys) for i in views[k] if i in number])
    np.savez(sys.argv[2], cameras=cameras, focal=lens[0] * 1000 / w, distortion=lens[1], points=X, observations=obs, step=STEP,
             frames=len(frames), rate=rate, size=(w, h))
