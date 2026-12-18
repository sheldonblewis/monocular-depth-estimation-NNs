"""KITTI calibration, and projection of LiDAR points into the left colour camera."""
import numpy as np


def parse_calib(text):
    """Parse a KITTI calibration file into {key: float array}; non-numeric lines are skipped."""
    out = {}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        try:
            out[key] = np.array([float(v) for v in value.split()])
        except ValueError:
            pass
    return out


def camera_params(cam):
    """Rectified stereo parameters, in pixels of the original rectified image and metres.

    KITTI's P_rect matrices are K[I|t], so P[0, 3] = f * t_x, and the difference between
    the right (03) and left (02) cameras gives f * baseline directly.
    """
    left, right = cam["P_rect_02"].reshape(3, 4), cam["P_rect_03"].reshape(3, 4)
    width, height = cam["S_rect_02"]
    focal = left[0, 0]
    return {"width": int(width), "height": int(height), "focal": float(focal),
            "cx": float(left[0, 2]), "cy": float(left[1, 2]),
            "baseline": float((left[0, 3] - right[0, 3]) / focal)}


def disparity_to_depth(disparity, params):
    """Metric depth from disparity given as a fraction of image width: z = f * B / d."""
    return params["focal"] * params["baseline"] / (disparity * params["width"])


def project_velodyne(points, cam, velo):
    """Project LiDAR points (N x 4: x, y, z, reflectance) into the left colour image.

    Returns (row, col, z, x_velo) per visible pixel, keeping the nearest point where several
    share a pixel. `z` is depth along the camera axis. `x_velo` is forward distance from the
    LiDAR, which the published Eigen-split evaluation code uses as depth; both are kept.
    """
    points = points[points[:, 0] > 0]
    xyz1 = np.column_stack([points[:, :3], np.ones(len(points))])
    velo_to_cam, rect = np.eye(4), np.eye(4)
    velo_to_cam[:3, :3], velo_to_cam[:3, 3] = velo["R"].reshape(3, 3), velo["T"]
    rect[:3, :3] = cam["R_rect_00"].reshape(3, 3)
    uvz = xyz1 @ (cam["P_rect_02"].reshape(3, 4) @ rect @ velo_to_cam).T
    front = uvz[:, 2] > 0
    uvz, x_velo = uvz[front], points[front, 0]

    width, height = cam["S_rect_02"].astype(int)
    # KITTI's calibration counts pixels from 1.
    col = np.round(uvz[:, 0] / uvz[:, 2]).astype(int) - 1
    row = np.round(uvz[:, 1] / uvz[:, 2]).astype(int) - 1
    ok = (col >= 0) & (col < width) & (row >= 0) & (row < height)
    row, col, z, x_velo = row[ok], col[ok], uvz[ok, 2], x_velo[ok]

    order = np.argsort(z, kind="stable")
    _, first = np.unique(row[order] * width + col[order], return_index=True)
    keep = order[first]
    return (row[keep].astype(np.uint16), col[keep].astype(np.uint16),
            z[keep].astype(np.float32), x_velo[keep].astype(np.float32))
