"""Compare upgrades one at a time, at 640x192, 10 epochs each.

    python scripts/compare.py DATA OUT [--quick]
"""
import sys, time
sys.path.insert(0, ".")
import torch
from depth.hints import hints
from depth.train import fit, load_images
from depth.net import DemoNet, Dinov2Encoder
from depth.dataset import StereoPairs

data, out = sys.argv[1:3]
quick = dict(epochs=1, max_steps=2, log_every=1) if "--quick" in sys.argv else {}
train, val = (StereoPairs(data, s, size=(640, 192)) for s in ("train", "val"))
images, (val_left,) = load_images(train), load_images(val, ("left",))
start = time.time()
teacher = hints(*images)
print(f"HINTS {time.time() - start:.0f} s, matched {(teacher > 0).float().mean():.2f}", flush=True)

RUNS = {"A_dinov2": (dict(), None), "B_finetune": (dict(tune=4), None),
        "C_hints": (dict(tune=4), teacher), "D_dense": (dict(tune=4, stride=8), teacher)}
for name, (options, hint) in RUNS.items():
    print("RUN", name, flush=True)
    torch.manual_seed(0)
    fit(DemoNet(Dinov2Encoder(**options)), images, hint, val, val_left, f"{out}/{name}", **quick)
    if torch.cuda.is_available():
        print(f"memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        torch.cuda.empty_cache()
