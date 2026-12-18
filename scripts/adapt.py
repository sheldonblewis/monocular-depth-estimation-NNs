"""Continue the stereo-only training on pairs rendered in the simulated city.

    python scripts/adapt.py runs/toronto weights/demo.pt weights/toronto.pt [STEPS]

The loss is the one used on KITTI: photo-consistency, smoothness, left-right consistency and stereo hints.
Training pairs are from the western half of the area. The exact depth of the eastern test pairs is used only for the report.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth.hints import hints
from depth.losses import multiscale_loss
from depth.net import DemoNet, Dinov2Encoder
from depth.train import DEVICE, augment, decoder_state, hint_loss

CROP, FB = 224, 0.58 * 0.532                                  # rows kept in cropped steps


def read(path):
    pair = torch.from_numpy(cv2.imread(str(path))[..., ::-1].copy()).permute(2, 0, 1)
    return pair.chunk(2, 1)


def batch(paths, top):
    """Two pairs cropped to the same rows, or one whole pair. Cropping rows keeps disparity per width unchanged."""
    left, right = (torch.stack(x) for x in zip(*map(read, paths)))
    if len(paths) > 1:
        left, right = left[..., top:top + CROP, :], right[..., top:top + CROP, :]
    return left, right, hints(left, right, workers=2)


def report(net, files):
    """Median ratio to the exact depth and mean relative error, by distance, on pixels under 150 m."""
    net.eval()
    ratio, truth = [], []
    with torch.no_grad():
        for f in files:
            d = net(read(f)[0][None].to(DEVICE).float() / 255)[0][0][0, 0].cpu().numpy()
            t = np.load(f.with_suffix(".npy"))
            ratio.append((FB / np.maximum(d, 1e-5) / t)[::4, ::4].ravel()), truth.append(t[::4, ::4].ravel())
    net.train()
    ratio, truth = np.concatenate(ratio), np.concatenate(truth)
    out = []
    for a, b in ((2, 10), (10, 25), (25, 50), (50, 100), (100, 150)):
        r = ratio[(truth >= a) & (truth < b)]
        out.append(f"{a}-{b} m: ratio {np.median(r):.2f} err {np.abs(r - 1).mean():.2f}")
    sky = ratio[truth > 1000] * truth[truth > 1000]
    return "  ".join(out) + f"  sky reads {np.median(sky):.0f} m"


if __name__ == "__main__":
    folder, start, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 2400
    train, test = (sorted((folder / s).glob("*.png")) for s in ("train", "test"))
    net = DemoNet(Dinov2Encoder(tune=4, stride=8)).to(DEVICE)
    net.load_state_dict(torch.load(start, map_location=DEVICE, weights_only=True), strict=False)
    print(len(train), "training pairs,", len(test), "test pairs\nbefore:", report(net, test), flush=True)
    tuned = [p for p in net.encoder.parameters() if p.requires_grad]
    rest = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    adam = torch.optim.AdamW([{"params": rest, "lr": 3e-4}, {"params": tuned, "lr": 2e-5}], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(adam, lambda s: min(1, (s + 1) / 50) * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * min(1, s / steps)))))
    rng, pool, begin = np.random.default_rng(0), ThreadPoolExecutor(2), time.time()

    def draw(step):
        picks = rng.choice(len(train), 1 if step % 4 == 0 else 2, replace=False)
        return pool.submit(batch, [train[i] for i in picks], int(rng.integers(0, 352 - CROP + 1)))

    queue, recent = [draw(s) for s in range(1, 5)], []
    for step in range(1, steps + 1):
        left, right, hint = queue.pop(0).result()
        queue.append(draw(step + 4))
        left, right, hint = augment(left.to(DEVICE).float() / 255, right.to(DEVICE).float() / 255, hint.to(DEVICE).float())
        outputs = net(left)
        loss, _ = multiscale_loss(outputs, left, right, photo="ssim", lam=0.03, sigma=0.1, lr=0.03)
        loss = loss + 0.1 * hint_loss(outputs, hint, left, right)
        adam.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rest + tuned, 1.0)
        adam.step(), schedule.step()
        recent.append(loss.detach())
        if step % 50 == 0:
            print(f"step {step}  loss {torch.stack(recent).mean().item():.4f}  {time.time() - begin:.0f} s", flush=True)
            recent = []
        if step % 600 == 0 or step == steps:
            print("after", step, report(net, test), flush=True)
            torch.save(decoder_state(net), out)
