"""Network for the CART-POLE model: state (x, v, theta, omega) -> control F (the force on the cart).
Same layout as SimpleNet (hidden widths 256-512-256-128-64, ReLU), but with 4 inputs and a single output.
"""
from Arch.base import NormalizedNet, controller_mlp

# 4 inputs (x, v, theta, omega), 1 output (F). Normalisation comes from NormalizedNet.
class CartpoleNet(NormalizedNet):
    def __init__(self):
        super().__init__(controller_mlp(4, 1), input_dim=4, output_dim=1)
