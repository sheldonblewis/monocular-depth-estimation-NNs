"""Write the network as a half-precision ONNX file that the page runs in the browser.

    python scripts/export.py [WEIGHTS] [OUT]

Input: one RGB image, 1 x 3 x 160 x 288, values 0 to 1. Output: depth in metres, 160 x 288,
negative where the left and right predictions disagree by more than 15%.
"""
import sys
from pathlib import Path

import onnx
import torch
from onnxconverter_common import float16

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from depth.losses import warp
from depth.net import DemoNet, Dinov2Encoder

SCALE = 0.548                                                  # corrects the depth for the smaller picture the page sends
FOCAL, BASELINE, SIZE = 0.58, 0.532, (160, 288)                # the training cameras: focal length / width, metres apart


class Depth(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        left, right = self.net(image)[0]
        unsure = (warp(right, -left)[0] - left).abs() > 0.15 * left
        depth = SCALE * FOCAL * BASELINE / left.clamp(min=1e-5)
        return torch.where(unsure, -depth, depth)[0, 0]


if __name__ == "__main__":
    weights = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "weights/toronto.pt")
    out = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "demo/data/depth.onnx")
    net = DemoNet(Dinov2Encoder(ROOT / "weights/dinov2_vits14_pretrain.pth", tune=4, stride=8)).eval()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False)
    torch.onnx.export(Depth(net.float()), torch.zeros(1, 3, *SIZE), str(out), input_names=["image"], output_names=["depth"],
                      opset_version=17, dynamo=False)
    half = float16.convert_float_to_float16(onnx.load(out), keep_io_types=True)
    for node in half.graph.node:                                 # the exporter's own casts still ask for full precision
        if node.op_type == "Cast" and "_cast" not in node.name:
            for a in node.attribute:
                if a.name == "to" and a.i == onnx.TensorProto.FLOAT:
                    a.i = onnx.TensorProto.FLOAT16
    onnx.save(half, out)
    print(out, f"{out.stat().st_size / 1e6:.1f} MB")
