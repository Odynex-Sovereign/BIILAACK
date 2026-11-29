import argparse
import torch
import torch.nn as nn
from .compiler import compile

def main():
    parser = argparse.ArgumentParser(description="BIILAACK SDK & Architecture Profiler CLI")
    parser.add_argument("--dim", type=int, default=4096, help="Hidden layer dimension")
    parser.add_argument("--tokens", type=int, default=128, help="Number of simulated tokens")
    args = parser.parse_args()

    layer = nn.Linear(args.dim, args.dim, bias=False)
    compiled = compile(layer, precision="adaptive-auto", coherent_pool=True)

    with torch.no_grad():
        _ = compiled(torch.randn(args.tokens, args.dim))

    bits_list = compiled.telemetry["precision_bits_used"]
    avg_bits = sum(bits_list) / len(bits_list)
    energy_list = compiled.telemetry["estimated_energy_ratio"]
    avg_energy_ratio = sum(energy_list) / len(energy_list)
    throughput_per_mw_gain = 1.0 / avg_energy_ratio
    cooling_reduction_pct = (1.0 - avg_energy_ratio) * 100.0

    print("=== BIILAACK Hardware & Photonic Fabric Simulation ===")
    print(f"Tokens Simulated       : {compiled.telemetry['tokens_processed']}")
    print(f"Effective Bit-Width    : {avg_bits:.2f}-bit (vs 16.0-bit FP16)")
    print(f"Tokens / MW Multiplier : {throughput_per_mw_gain:.2f}x")
    print(f"Power & Cooling Cut    : {cooling_reduction_pct:.1f}%")

if __name__ == "__main__":
    main()
