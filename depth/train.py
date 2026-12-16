"""Training: self-supervised stereo loss, optional stereo hints, optional encoder fine-tuning."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from depth.edges import occlusion_error
from depth.losses import multiscale_loss, photo_difference, warp
from depth.metrics import NAMES, score

DEVICE = ("cuda" if torch.cuda.is_available() else
          "mps" if torch.backends.mps.is_available() else "cpu")


def load_images(data, sides=("left", "right")):
    """Decode a whole split into memory as 8-bit tensors, so training never waits for the disk."""
    def read(i):
        return [(data._image(s, data.names[i]) * 255).round().byte() for s in sides]
    with ThreadPoolExecutor(8) as pool:
        columns = zip(*pool.map(read, range(len(data))))
        return [torch.stack(c) for c in columns]


def predict(net, left, batch=16):
    """Left disparity maps, N x H x W, from 8-bit left images."""
    net.eval()
    with torch.no_grad():
        maps = [net(x.to(DEVICE).float() / 255)[0][0][:, 0].float().cpu() for x in left.split(batch)]
    net.train()
    return torch.cat(maps).numpy()


def decoder_state(net):
    """Everything except a frozen encoder, whose weights are public."""
    frozen = {name for name, p in net.named_parameters() if not p.requires_grad}
    return {k: v.cpu() for k, v in net.state_dict().items() if k not in frozen}


def augment(left, right, hint):
    """Mirror whole pairs (the views and their hints swap), then shared gamma, brightness and colour."""
    b = len(left)
    flip = torch.rand(b, 1, 1, 1, device=left.device) < 0.5
    left, right = torch.where(flip, right.flip(-1), left), torch.where(flip, left.flip(-1), right)
    if hint is not None:
        hint = torch.where(flip, hint.flip(1).flip(-1), hint)
    change = (torch.rand(b, 1, 1, 1, device=left.device) < 0.5).float()
    u = lambda lo, hi, c=1: torch.empty(b, c, 1, 1, device=left.device).uniform_(lo, hi)
    gamma, gain = 1 + change * (u(0.8, 1.2) - 1), 1 + change * (u(0.5, 2.0) * u(0.8, 1.2, 3) - 1)
    left, right = ((x.clamp(min=1e-4) ** gamma * gain).clamp(0, 1) for x in (left, right))
    return left, right, hint


def hint_loss(outputs, hint, left, right):
    """Follow the hint wherever it explains the images better than the current prediction does."""
    total = 0
    for view, (here, there, sign) in enumerate(((left, right, -1), (right, left, 1))):
        target = hint[:, view:view + 1]
        with torch.no_grad():
            cost = lambda d: photo_difference(warp(there, sign * d)[0], here, "ssim")
            trust = (target > 0) & (cost(target) < cost(outputs[0][view]))
        for scale in outputs:
            d = F.interpolate(scale[view], here.shape[-2:], mode="bilinear", align_corners=False)
            off = torch.log1p((d - target).abs() * here.shape[-1])
            total = total + (off * trust).sum() / trust.sum().clamp(min=1) / len(outputs)
    return total


def fit(net, images, hint, val, val_left, out, epochs=10, batch=8, rate=3e-4, encoder_rate=2e-5, hint_weight=0.1,
        ramp=500, seed=0, log_every=230, max_steps=None, **loss):
    options = {**dict(photo="ssim", lam=0.03, sigma=0.1, lr=0.03), **loss}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    net.to(DEVICE).train()
    left, right = images
    tuned = [p for p in net.encoder.parameters() if p.requires_grad]
    rest = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    adam = torch.optim.AdamW([{"params": rest, "lr": rate}, {"params": tuned, "lr": encoder_rate}], weight_decay=1e-4)
    steps = epochs * (len(left) // batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        adam, lambda s: min(1, (s + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(1, s / steps)))))
    mixed = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    log, recent, step, start = [], [], 0, time.time()
    for epoch in range(1, epochs + 1):
        for pick in torch.randperm(len(left))[:len(left) // batch * batch].split(batch):
            step += 1
            to = lambda x: x[pick].to(DEVICE).float()
            l, r, h = augment(to(left) / 255, to(right) / 255, None if hint is None else to(hint))
            with torch.autocast("cuda", torch.float16, enabled=mixed):
                outputs = net(l)
            outputs = [(a.float(), b.float()) for a, b in outputs]
            total, _ = multiscale_loss(outputs, l, r, **{**options, "lam": options["lam"] * min(1, step / ramp)})
            if hint is not None:
                total = total + hint_weight * hint_loss(outputs, h, l, r)
            adam.zero_grad()
            scaler.scale(total).backward()
            scaler.unscale_(adam)
            torch.nn.utils.clip_grad_norm_(rest + tuned, 1.0)
            scaler.step(adam)
            scaler.update()
            schedule.step()
            recent.append(total.detach())
            if step % log_every == 0:
                mean = torch.stack(recent).mean().item()
                assert np.isfinite(mean), f"loss is {mean} at step {step}"
                print(f"step {step}/{steps}  loss {mean:.4f}  {time.time() - start:.0f} s", flush=True)
                recent = []
            if max_steps and step >= max_steps:
                break
        maps = predict(net, val_left, batch=8)
        s, wrong = score(val, maps).mean(0), np.nanmean(occlusion_error(val, maps))
        log.append({"epoch": epoch, "seconds": time.time() - start, "occlusion": float(wrong), **dict(zip(NAMES, s.tolist()))})
        print(f"epoch {epoch}: OCCLUSION {wrong:.3f}  abs_rel {s[0]:.3f}  rmse {s[2]:.2f}  d<1.25 {s[4]:.3f}", flush=True)
        torch.save(decoder_state(net), out / "weights.pt")
        (out / "log.json").write_text(json.dumps({"options": options, "hints": hint is not None, "log": log}, indent=1))
        if max_steps and step >= max_steps:
            break
    return log
