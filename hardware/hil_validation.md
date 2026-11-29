# BIILAACK-Edge Hardware-in-the-Loop (HIL) Validation Plan

## 1. Testbed Architecture
The HIL benchtop validates off-grid power harvesting and solid-state thermal dissipation under simulated sustained inference loads before 3nm/2nm MPW tape-out.

* **Power Source:** Multi-junction Gallium Arsenide (GaAs) solar array emulator with programmable irradiance profiles (200 W/m² to 1,000 W/m²).
* **Thermal Plate:** Magneto-acoustic ferrofluid closed-loop heat exchanger driven by variable-frequency electromagnetic coils (zero mechanical pumps).
* **Compute Emulator:** FPGA emulation board running the `biilaack-mlir` RISC-V control plane (`EntropyMonitor()` and `ThermalRouter()`).

## 2. Key Validation Metrics & Pass Criteria

| Test Case | Target Metric | Pass Threshold |
| :--- | :--- | :--- |
| **Cold-Start Autonomous Boot** | Time from zero-charge to active inference under 400 W/m² irradiance | `< 4.5 seconds` |
| **Thermal Runaway Suppression** | Peak junction temperature delta under 100% synthetic GEMM duty cycle | `ΔT ≤ 18 °C` above ambient |
| **Optical Rerouting Latency** | `ThermalRouter()` packet diversion upon simulated hotspot trigger | `< 850 nanoseconds` |
| **Net Power Autonomy** | Continuous tokens/sec sustained purely on GaAs + buffer storage | `≥ 24 hours` zero-grid draw |

## 3. Telemetry & Data Logging
* **Sampling Rate:** 10 kHz thermal/voltage telemetry streamed over isolated UART/USB to host verification suite.
* **Trace Format:** Exported as OpenTelemetry / CSV traces for direct correlation against `sdk/biilaack` energy ratio estimates.
