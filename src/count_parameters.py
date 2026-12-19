"""Model size and cost of SSGNet .

Counts the trainable parameters of the model in model.py and the multiply-accumulate
operations (MACs) of one epoch with dense adjacency multiplication.

    python count_parameters.py
"""

import numpy as np

from config import N_NODE_FEATURES, HIDDEN_DIM, GCN_LAYERS, MLP_DIM
from model import BrainLatSSGNetV3

ATT_HIDDEN = 32


def macs_per_epoch(c, k):
    f, h = N_NODE_FEATURES, HIDDEN_DIM
    n_conv = 2 * GCN_LAYERS                       # two graph-convolutional layers per residual block
    projection = c * f * h
    graph_conv = n_conv * (c * c * h + c * h * h)  # A @ H, then the linear layer
    attention = c * h * ATT_HIDDEN + c * ATT_HIDDEN
    classifier = 3 * h * MLP_DIM + MLP_DIM * k
    return projection + graph_conv + attention + classifier


if __name__ == "__main__":
    for k in (2, 3):
        m = BrainLatSSGNetV3(np.eye(128, dtype=np.float32), n_classes=k)
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"{k} classes: {n:,} trainable parameters")
    for c in (128, 19):
        print(f"{c} channels: {macs_per_epoch(c, 3) / 1e6:.2f} million MACs per epoch")
