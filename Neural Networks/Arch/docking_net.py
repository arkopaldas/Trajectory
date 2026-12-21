"""Network for the DOCKING model: state (x, y, vx, vy) -> control (ax, ay).
Same layout as SimpleNet (hidden widths 256-512-256-128-64, ReLU), but with 4 inputs.
"""
from Arch.base import NormalizedNet, controller_mlp

# 4 inputs (x, y, vx, vy), 2 outputs (ax, ay). Normalisation comes from NormalizedNet.
class DockingNet(NormalizedNet):
    def __init__(self):
        super().__init__(controller_mlp(4, 2), input_dim=4, output_dim=2)
