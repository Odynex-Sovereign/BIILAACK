# BIILAACK-Core

**Bidirectional Interleaved In-Memory Logic, Adaptive Acceleration, Coherent Kernel**

[![SDK & Benchmark Smoke Test](https://github.com)](https://github.com)
[![Python 3.11+](https://shields.io)](https://python.org)
[![PyTorch 2.x](https://shields.io)](https://pytorch.org)
[![MLIR / LLVM](https://shields.io)](compiler/README.md)
[![License: Evaluation](https://shields.io)](LICENSE)

*Next-generation compute-in-memory and optical AI fabric engineered by **Odynex Axis Logistics LLC**.*

---

## 📋 Table of Contents
- [Overview](#-overview)
- [System Architecture](#-system-architecture)
- [Key Innovations](#-key-innovations)
- [Quickstart](#-quickstart)
- [Benchmarks & Validation](#-benchmarks--validation)
- [Repository Structure](#-repository-structure)
- [Roadmap](#-roadmap)
- [License & Intellectual Property](#-license--intellectual-property)

---

## 🚀 Overview
### Architectural Comparison (Target Envelope)

| Metric | Conventional HBM GPU (Copper) | **BIILAACK (3D-CIM + DWDM Photonics)** | Architectural Advantage |
| :--- | :--- | :--- | :--- |
| **Weight Data Movement** | Off-die HBM3e → L2 → SRAM | **Zero-Copy In-Memory (3D-CIM)** | Eliminates memory wall fetch energy |
| **Inter-Node Fabric** | Copper traces + retimers + switches | **Bidirectional Co-Packaged Optics** | Slashes resistive interconnect heat |
| **Inference Precision** | Static (`FP16` / `FP8` / `INT4`) | **Dynamic Per-Token (`1.58-bit` to `FP16`)** | Entropy-driven bit-width compression |
| **Throughput Efficiency** | `1.0x` Baseline Tokens / MW | **`4.75x` Target Tokens / MW** | Higher compute density per rack |
| **Facility Cooling Load** | High liquid/chiller overhead | **`>75%` Reduction** (Pump-free on Edge) | Lower TCO & off-grid edge viability |
**BIILAACK** eliminates the Von Neumann memory wall and inter-node networking bottlenecks in hyperscale AI inference and autonomous edge systems. By executing matrix math directly inside 3D-stacked memory arrays and linking nodes via full-duplex silicon photonics, BIILAACK is architected to deliver **4.75x higher throughput per megawatt** while reducing cooling and electricity consumption by over **75%**.

This repository hosts the **functional pre-silicon simulator**, **`biilaack-mlir` compiler specifications**, **analytical roofline/Transformer benchmarks**, and **Hardware-in-the-Loop (HIL) validation plans**.

---

## 🛠 System Architecture

| Layer | Technologies | Responsibility |
| :--- | :--- | :--- |
| **User & Framework API** | `Python 3.11+`, `PyTorch 2.x`, `JAX`, `ONNX` | Zero-rewrite model ingestion, fake-quantization simulator, and developer CLI |
| **Compiler & Graph IR** | `MLIR`, `LLVM`, `C++20`, `Triton` | Static graph partitioning and zero-copy tensor mapping ([Spec](compiler/README.md)) |
| **On-Die Control Plane** | `RISC-V Embedded C`, `Custom Firmware` | Real-time activation entropy quantization and thermal packet routing |
| **Hardware & Silicon** | `3D Hybrid-Bonded CIM`, `DWDM Photonics`, `CXL 3.1` | Mixed-signal in-memory MAC arrays and optical interconnects ([Specs](hardware/specs.md)) |
| **Edge Variant (`BIILAACK-Edge`)** | `GaAs Solar`, `Magneto-Acoustic Ferrofluid` | Off-grid energy harvesting and solid-state pump-free cooling ([HIL Plan](hardware/hil_validation.md)) |

```mermaid
flowchart TD
    A["<b>USER SPACE</b><br/>PyTorch 2.x / JAX / ONNX / biilaack-cli"] --> B["<b>COMPILER (biilaack-mlir)</b><br/>Graph Lowering, Entropy Probes & Zero-Copy Partitioning"]
    B --> C["<b>ON-DIE CONTROL PLANE (RISC-V)</b><br/>EntropyMonitor() -> 1.58-bit to FP16 | ThermalRouter() -> Optical Rerouting"]
    C --> D["<b>SILICON & PHOTONIC FABRIC</b><br/>3D Hybrid-Bonded CIM + Unified [SRAM &lt;-&gt; HBM &lt;-&gt; CXL 3.1] &lt;== DWDM Optical I/O ==&gt;"]
```

---

## ⚡ Key Innovations

* **Bidirectional Optical Interconnects:** Full-duplex co-packaged optics (CPO) eliminate copper switching gear and resistive heat.
* **Interleaved Coherent Memory:** Hardware-managed cache coherence unifies SRAM, 3D-HBM, and pooled CXL 3.1 memory into one flat address space.
* **In-Memory Mixed-Signal Logic:** Executes static model weights directly inside 3D-stacked memory bitcells, removing HBM-to-SRAM data movement bottlenecks.
* **Adaptive Per-Token Precision:** Scales bit-width dynamically (`1.58-bit` ternary, `INT4`, `FP8`, `FP16`) per token based on real-time activation entropy.

---

## 💻 Quickstart

### 1. Install the Functional Simulator
```bash
git clone https://github.com
cd BIILAACK
pip install -e .
```

### 2. Run Dynamic Per-Token Precision Simulation
```python
import torch
import torch.nn as nn
import biilaack

# Wrap any standard PyTorch module with BIILAACK adaptive precision
layer = nn.Linear(4096, 4096, bias=False).eval()
model = biilaack.compile(
    layer,
    precision="adaptive-auto",
    coherent_pool=True
)

with torch.no_grad():
    output = model(torch.randn(64, 4096))

print("Bit-widths selected:", model.telemetry["precision_bits_used"])
```

### 3. Run the Terminal Profiler CLI
```bash
biilaack-cli --dim 4096 --tokens 128
```

---

## 📊 Benchmarks & Validation

* **Single-Layer Roofline Telemetry:** `python benchmarks/run_roofline.py`
* **Multi-Layer Transformer Signal Fidelity:** `python benchmarks/transformer_eval.py`
* **Interactive Walkthrough Notebook:** Open [`examples/walkthrough.ipynb`](examples/walkthrough.ipynb) directly in GitHub to inspect mixed-entropy quantization traces.

---

## 📂 Repository Structure

```text
BIILAACK/
├── .github/                  # CI/CD workflows, issue & PR templates
├── benchmarks/               # Roofline and multi-layer Transformer evaluations
├── compiler/                 # biilaack-mlir dialect and lowering specifications
├── docs/                     # Architectural whitepapers and ESG models
├── examples/                 # Interactive Jupyter walkthrough notebooks
├── hardware/                 # 3D-CIM, optical specs, and Edge HIL validation plans
├── sdk/biilaack/             # Python functional simulator and CLI source
├── tests/                    # Automated pytest suite
├── CHANGELOG.md              # Release history
├── CONTRIBUTING.md           # Evaluation and contribution guidelines
├── LICENSE                   # Software & Architecture Evaluation License
├── pyproject.toml            # Python package configuration
├── SECURITY.md               # Vulnerability disclosure policy
└── README.md                 # Project overview
```

---

## 🗺 Roadmap

- [x] **Phase 0:** Core architectural specification, unit economics, and ESG modeling
- [x] **Phase 1a:** Functional Python simulator, adaptive precision emulator, and roofline benchmarks
- [ ] **Phase 1b:** Cycle-accurate RTL simulator & `biilaack-mlir` compiler prototype on FPGA
- [ ] **Phase 2:** Benchtop validation of `BIILAACK-Edge` (GaAs solar + ferrofluid thermal plate)
- [ ] **Phase 3:** 3nm/2nm Multi-Project Wafer (MPW) test shuttle tape-out

---

## 📜 License & Intellectual Property

**Copyright © 2026 Odynex Axis Logistics LLC. All Rights Reserved.**

* **Evaluation License:** The simulator software and documentation in this repository are provided under the [BIILAACK Software & Architecture Evaluation License](LICENSE) strictly for internal evaluation, academic research, and benchmarking.
* **Patent & Proprietary Notice:** Underlying 3D-CIM bitcell architectures, bidirectional silicon photonic interconnects, and dynamic entropy quantization methods are **Patent Pending** and proprietary to **Odynex Axis Logistics LLC**.
* **Enterprise & Foundry Inquiries:** To request access to private RTL repositories or discuss commercial licensing, open a [Technical Evaluation Inquiry](https://github.com).
