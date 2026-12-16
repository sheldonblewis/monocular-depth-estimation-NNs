"""Classical stereo (semi-global matching, OpenCV) on the training pairs, as an extra teacher.

No depth labels are involved. The idea is from Watson et al., "Self-Supervised Monocular Depth Hints", ICCV 2019.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch


def match(left, right, levels):
    """Left disparity in pixels, H x W float32; 0 where no reliable match was found."""
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=levels, blockSize=3, P1=8 * 3 * 9, P2=32 * 3 * 9,
                                 disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=80, speckleRange=1,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    pad = lambda x: cv2.copyMakeBorder(x, 0, 0, levels, 0, cv2.BORDER_REPLICATE)
    d = sgbm.compute(pad(left), pad(right))[:, levels:].astype(np.float32) / 16
    d[d < 0.5] = 0
    return d


def hints(left, right, workers=4):
    """Both views' disparities as fractions of the width, N x 2 x H x W half precision, from N x 3 x H x W bytes."""
    width = left.shape[-1]
    levels = int(np.ceil(0.16 * width / 16)) * 16            # nearest depth about 2 m
    cv2.setNumThreads(1)

    def one(i):
        l, r = (np.ascontiguousarray(x[i].permute(1, 2, 0).numpy()) for x in (left, right))
        flip = lambda x: np.ascontiguousarray(x[:, ::-1])
        d = np.stack([match(l, r, levels), flip(match(flip(r), flip(l), levels))]) / width
        return torch.from_numpy(d).half()
    with ThreadPoolExecutor(workers) as pool:
        return torch.stack(list(pool.map(one, range(len(left)))))
