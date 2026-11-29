import time
import torch
import torch.nn as nn
from biilaack import compile

def run_benchmark():
    # Simulated transformer projection layer
    dim = 4096
    dummy_layer = nn.Linear(dim, dim, bias=False)
    compiled_layer = compile(dummy_layer, precision="adaptive-auto", coherent_pool=True)

    # Simulate 64 tokens with varying activation entropy
    tokens = torch.randn(64, dim)
    
    start = time.perf_counter()
    with torch.no_grad():
        _ = compiled_layer(tokens)
    elapsed_ms = (time.perf_counter() - start) * 1000

    avg_bits = sum(compiled_layer.telemetry["precision_bits_used"]) / len(compiled_layer.telemetry["precision_bits_used"])
    memory_reduction = 16.0 / avg_bits

    print("=== BIILAACK Functional Telemetry ===")
    print(f"Tokens Processed : {compiled_layer.telemetry['tokens_processed']}")
    print(f"Avg Bit-Width    : {avg_bits:.2f}-bit (vs 16.0-bit baseline)")
    print(f"Memory Bandwidth : {memory_reduction:.2f}x reduction")
    print(f"Host Sim Latency : {elapsed_ms:.2f} ms")

if __name__ == "__main__":
    run_benchmark()
