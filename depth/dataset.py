"""PyTorch dataset over the cached KITTI subset."""
import copy
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class StereoPairs(Dataset):
    """Rectified stereo pairs as float tensors in [0, 1], shape 3 x H x W.

    Each item has `left`, `right`, `fb` (focal * baseline / image width, so that
    depth = fb / disparity when disparity is a fraction of the width) and `name`.
    """

    def __init__(self, root, split, size=None, augment=False):
        self.root, self.size, self.augment = Path(root), size, augment
        self.names = (self.root / f"{split}.txt").read_text().split()
        self.calibration = json.loads((self.root / "calibration.json").read_text())

    def __len__(self):
        return len(self.names)

    def subset(self, indices):
        """The same dataset with only some of its frames."""
        part = copy.copy(self)
        part.names = [self.names[i] for i in indices]
        return part

    def params(self, name):
        return self.calibration[name[:10]]

    def _image(self, side, name):
        image = Image.open(self.root / side / f"{name}.jpg")
        if self.size and image.size != tuple(self.size):
            image = image.resize(self.size, Image.LANCZOS)
        return torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255

    def __getitem__(self, i):
        name = self.names[i]
        left, right = self._image("left", name), self._image("right", name)
        if self.augment:
            left, right = augment_pair(left, right)
        p = self.params(name)
        fb = torch.tensor(p["focal"] * p["baseline"] / p["width"], dtype=torch.float32)
        return {"left": left, "right": right, "fb": fb, "name": name}

    def lidar(self, name):
        """LiDAR depth of a validation or test frame: row, col (original-resolution pixels), z, x_velo."""
        with np.load(self.root / "depth" / f"{name}.npz") as f:
            return {key: f[key] for key in f.files}


def augment_pair(left, right):
    """Augmentations of Godard et al. 2017: mirror, then shared gamma, brightness and colour."""
    if torch.rand(()) < 0.5:
        # Mirroring reverses the cameras' order, so the images swap roles. Disparity stays positive.
        left, right = right.flip(-1), left.flip(-1)
    if torch.rand(()) < 0.5:
        gamma = torch.empty(()).uniform_(0.8, 1.2)
        gain = torch.empty(()).uniform_(0.5, 2.0) * torch.empty(3, 1, 1).uniform_(0.8, 1.2).to(left.device)
        left, right = ((x ** gamma * gain).clamp(0, 1) for x in (left, right))
    return left, right
