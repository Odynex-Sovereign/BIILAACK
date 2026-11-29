import torch
import torch.nn as nn
import torch.nn.functional as F
from biilaack.cosim import ThermalOpticalCoSimulator

def run_thermal_optical_cosim():
    base_layer = nn.Linear(1024, 1024, bias=False).eval()
    cosim = ThermalOpticalCoSimulator(base_layer, precision="adaptive-auto")

    # Simulate 20 back-to-back mixed-entropy inference bursts
    fidelities = list()
    for step in range(20):
        x = torch.randn(32, 1024) * (0.1 if step % 3 == 0 else 1.0)
        if step % 2 == 0:
            x[:, 0] += 12.0  # Low-entropy burst
        with torch.no_grad():
            ref = base_layer(x)
            out = cosim(x)
            fidelities.append(F.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item())

    avg_fidelity = sum(fidelities) / len(fidelities)
    peak_temp = max(cosim.telemetry["die_temp_history_c"])

    print("=== BIILAACK Phase 1b Thermal-Optical & Analog Co-Simulation ===")
    print(f"Total Tokens Processed : {cosim.telemetry['tokens_processed']}")
    print(f"Peak Die Temperature   : {peak_temp:.2f} °C (Ferrofluid + ThermalRouter active)")
    print(f"Optical Reroutes Fired : {cosim.telemetry['optical_reroutes']}")
    print(f"Mean Signal Fidelity   : {avg_fidelity:.4f}")

if __name__ == "__main__":
    run_thermal_optical_cosim()
