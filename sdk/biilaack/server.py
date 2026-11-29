from fastapi import FastAPI
from fastapi.responses import HTMLResponse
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
    dim: int = Field(default=1024, ge=64, le=8192)
    tokens: int = Field(default=64, ge=1, le=2048)
    entropy_bias: float = Field(default=0.0, ge=0.0, le=20.0)

class CoSimRequest(BaseModel):
    dim: int = Field(default=512, ge=64, le=4096)
    steps: int = Field(default=12, ge=1, le=100)
    ambient_temp_c: float = Field(default=25.0, ge=0.0, le=60.0)

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>BIILAACK-Core | Live Photonic & 3D-CIM Simulator</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0a0d14; color: #e2e8f0; margin: 0; padding: 24px; }
    .container { max-width: 780px; margin: 0 auto; }
    .badge { display: inline-block; background: rgba(6, 182, 212, 0.15); color: #22d3ee; padding: 4px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; border: 1px solid rgba(34, 211, 238, 0.3); }
    h1 { font-size: 28px; margin: 12px 0 6px; color: #ffffff; }
    p.sub { color: #94a3b8; font-size: 15px; margin-bottom: 24px; }
    .card { background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 20px; margin-bottom: 20px; }
    .nda-card { background: linear-gradient(145deg, #0f172a, #111827); border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 12px; padding: 20px; margin-bottom: 20px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 12px; margin-top: 16px; }
    .metric { background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 14px; }
    .metric-val { font-size: 22px; font-weight: 700; color: #38bdf8; }
    .metric-lbl { font-size: 12px; color: #94a3b8; margin-top: 4px; }
    label { display: block; font-size: 13px; color: #cbd5e1; margin: 12px 0 6px; }
    input[type=range] { width: 100%; accent-color: #22d3ee; }
    .btn { display: inline-block; text-align: center; box-sizing: border-box; background: linear-gradient(90deg, #0284c7, #06b6d4); color: #fff; border: none; padding: 12px 20px; border-radius: 8px; font-weight: 600; font-size: 14px; cursor: pointer; margin-top: 16px; width: 100%; text-decoration: none; }
    .btn-outline { display: inline-block; text-align: center; box-sizing: border-box; background: rgba(56, 189, 248, 0.12); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.45); padding: 12px 20px; border-radius: 8px; font-weight: 600; font-size: 14px; cursor: pointer; margin-top: 12px; width: 100%; text-decoration: none; }
    .btn:hover, .btn-outline:hover { opacity: 0.9; }
    .footer { text-align: center; font-size: 12px; color: #64748b; margin-top: 28px; }
    .footer a { color: #38bdf8; text-decoration: none; }
  </style>
</head>
<body>
  <div class="container">
    <span class="badge">● LIVE PRE-SILICON TELEMETRY</span>
    <h1>BIILAACK-Core Interactive Simulator</h1>
    <p class="sub">3D Compute-in-Memory + Bidirectional Silicon Photonics &bull; Engineered by <strong>Odynex Axis Logistics LLC</strong></p>

    <div class="card">
      <h3 style="margin-top:0;">Dynamic Per-Token Precision &amp; Thermal-Optical Simulator</h3>
      <label>Token Predictability / Entropy Bias: <strong id="biasVal">6.0</strong> (Higher = lower entropy &rarr; 1.58-bit CIM)</label>
      <input type="range" id="bias" min="0" max="18" step="1" value="6" oninput="document.getElementById('biasVal').innerText=this.value">

      <label>Simulated Token Batch Size: <strong id="tokVal">128</strong></label>
      <input type="range" id="tokens" min="32" max="512" step="32" value="128" oninput="document.getElementById('tokVal').innerText=this.value">

      <button class="btn" onclick="runSim()">Run Live Silicon &amp; Optical Simulation</button>

      <div class="grid" id="results">
        <div class="metric"><div class="metric-val" id="m-bits">--</div><div class="metric-lbl">Effective Bit-Width</div></div>
        <div class="metric"><div class="metric-val" id="m-mw">--</div><div class="metric-lbl">Tokens / MW Gain</div></div>
        <div class="metric"><div class="metric-val" id="m-cool">--</div><div class="metric-lbl">Power &amp; Cooling Cut</div></div>
        <div class="metric"><div class="metric-val" id="m-temp">--</div><div class="metric-lbl">Peak Die Temp (&deg;C)</div></div>
      </div>
    </div>

    <div class="nda-card">
      <h3 style="margin-top:0; color:#ffffff;">Enterprise Licensing, Acquisition &amp; NDA Data Room</h3>
      <p style="font-size:14px; color:#cbd5e1; line-height:1.5; margin-bottom:8px;">
        Underlying 3D-CIM bitcell architectures, bidirectional DWDM waveguide layouts, patent filings, and full RTL/compiler specifications are proprietary to <strong>Odynex Axis Logistics LLC</strong> and disclosed strictly under an executed Non-Disclosure Agreement (NDA).
      </p>
      <a class="btn-outline" href="https://github.com" target="_blank">Request NDA &amp; Private Data Room Access &rarr;</a>
    </div>

    <div class="footer">
      Copyright &copy; 2026 Odynex Axis Logistics LLC &bull; Patent Pending &bull;
      <a href="/docs">API Docs (/docs)</a> &bull;
      <a href="https://github.com" target="_blank">GitHub Repository</a>
    </div>
  </div>

  <script>
    async function runSim() {
      const bias = parseFloat(document.getElementById('bias').value);
      const tokens = parseInt(document.getElementById('tokens').value);
      const [simRes, coRes] = await Promise.all([
        fetch('/simulate', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({dim: 1024, tokens: tokens, entropy_bias: bias}) }).then(r => r.json()),
        fetch('/cosim', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({dim: 512, steps: 10, ambient_temp_c: 25.0}) }).then(r => r.json())
      ]);
      document.getElementById('m-bits').innerText = simRes.effective_bit_width + '-bit';
      document.getElementById('m-mw').innerText = simRes.tokens_per_mw_multiplier + 'x';
      document.getElementById('m-cool').innerText = simRes.power_and_cooling_reduction_pct + '%';
      document.getElementById('m-temp').innerText = coRes.peak_die_temp_c + ' °C';
    }
    runSim();
  </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def root():
    return DASHBOARD_HTML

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
