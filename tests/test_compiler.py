import torch
import torch.nn as nn
from biilaack import compile

def test_adaptive_precision_routing():
    layer = nn.Linear(128, 128, bias=False)
    compiled = compile(layer, precision="adaptive-auto", coherent_pool=True)

    # Low-entropy input (peaked distribution) -> should trigger low bit-width (1.58 or 4.0)
    low_entropy_input = torch.zeros(8, 128)
    low_entropy_input[:, 0] = 20.0
    _ = compiled(low_entropy_input)

    # High-entropy input (uniform-like distribution) -> should trigger higher bit-width (8.0 or 16.0)
    high_entropy_input = torch.randn(8, 128) * 0.1
    _ = compiled(high_entropy_input)

    bits_used = compiled.telemetry["precision_bits_used"]
    assert len(bits_used) == 2
    assert bits_used[0] < bits_used[1]
    assert compiled.telemetry["tokens_processed"] ==16
