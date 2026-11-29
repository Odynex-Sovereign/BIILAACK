from fastapi import FastAPI
from pydantic import BaseModel, Field
import torch
import torch.nn as nn
import torch.nn.functional as F
from .compiler import compile
from .cosim import ThermalOpticalCoSimulator

app = FastAPI(
    title="BIILAACK Photonic & 3D-CIM Simulator API",
    description="Live adaptive per-token precision, thermal-optical co-simulation, and Tokens/MW telemetry by Odynex Axis Logistics LLC.",
    version="0.1.0",
)

class SimulationRequest(BaseModel):
    dim: int = Field(default=1024, ge=64, le=8192, description="Hidden layer dimension")
    tokens: int = Field(default=64, ge=1, le=2048, description="Number of simulated tokens")
    entropy_bias: float = Field(default=0.0, ge=0.0, le=20.0, description="Higher bias simulates predictable tokens (triggers 1.58-bit CIM)")

class CoSimRequest(BaseModel):
    dim: int = Field(default=512, ge=64, le=4096, description="Hidden layer dimension")
    steps: int = Field(default=12, ge=1, le=100, description="Number of back-to-back inference bursts")
    ambient_temp_c: float = Field(default=25.0, ge=0.0, le=60.0, description="Ambient operating temperature (°C)")

@app.get("/")
def root():
    return {
        "service": "BIILAACK-Core Functional & Thermal-Optical Simulator",
        "status": "online",
        "interactive_docs": "/docs",
        "endpoints": ["POST /simulate", "POST /cosim"],
    }

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/simulate")
def simulate_workload(req: SimulationRequest):
    layer = nn.Linear(req.dim, req.dim, bias=False).eval()
    compiled = compile(layer, precision="adaptive-auto", coherent_pool=True)

    batch = torch.randn(req.tokens, req.dim) * 0.2
    if req.entropy_bias > 0:
        batch[:, 0] += req.entropy_bias

    with torch.no_grad():
        _ = compiled(batch)

    bits_list = compiled.telemetry["precision_bits_used"]
    energy_list = compiled.telemetry["estimated_energy_ratio"]
    avg_bits = sum(bits_list) / len(bits_list)
    avg_energy = sum(energy_list) / len(energy_list)

    return {
        "tokens_processed": compiled.telemetry["tokens_processed"],
        "effective_bit_width": round(avg_bits, 2),
        "tokens_per_mw_multiplier": round(1.0 / avg_energy, 2),
        "power_and_cooling_reduction_pct": round((1.0 - avg_energy) * 100.0, 1),
    }

@app.post("/cosim")
def run_thermal_optical_cosim(req: CoSimRequest):
    layer = nn.Linear(req.dim, req.dim, bias=False).eval()
    cosim = ThermalOpticalCoSimulator(layer, precision="adaptive-auto", ambient_temp_c=req.ambient_temp_c)

    fidelities = list()
    for step in range(req.steps):
        x = torch.randn(32, req.dim) * (0.1 if step % 3 == 0 else 1.0)
        if step % 2 == 0:
            x[:, 0] += 12.0
        with torch.no_grad():
            ref = layer(x)
            out = cosim(x)
            fidelities.append(F.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item())

    return {
        "tokens_processed": cosim.telemetry["tokens_processed"],
        "peak_die_temp_c": max(cosim.telemetry["die_temp_history_c"]),
        "optical_reroutes_fired": cosim.telemetry["optical_reroutes"],
        "mean_signal_fidelity": round(sum(fidelities) / len(fidelities), 4),
    }
