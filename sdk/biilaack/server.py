from fastapi import FastAPI
from pydantic import BaseModel, Field
import torch
import torch.nn as nn
from .compiler import compile

app = FastAPI(
    title="BIILAACK Photonic & 3D-CIM Simulator API",
    description="Live adaptive per-token precision and Tokens/MW telemetry simulator by Odynex Axis Logistics LLC.",
    version="0.1.0",
)

class SimulationRequest(BaseModel):
    dim: int = Field(default=1024, ge=64, le=8192, description="Hidden layer dimension")
    tokens: int = Field(default=64, ge=1, le=2048, description="Number of simulated tokens")
    entropy_bias: float = Field(default=0.0, ge=0.0, le=20.0, description="Higher bias simulates predictable tokens (triggers 1.58-bit CIM)")

@app.get("/")
def root():
    return {
        "service": "BIILAACK-Core Functional Simulator",
        "status": "online",
        "interactive_docs": "/docs",
        "simulate_endpoint": "POST /simulate",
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
