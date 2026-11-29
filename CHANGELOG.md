# Changelog

All notable changes to the **BIILAACK** SDK, compiler specifications, and architectural simulator will be documented in this file.

## - 2026-11-29
### Added
- **Python Functional Simulator (`sdk/biilaack`):** Initial release of `biilaack.compile()` supporting dynamic per-token entropy estimation and fake-quantization routing across `1.58-bit` (Ternary), `INT4`, `FP8`, and `FP16`.
- **Developer CLI (`biilaack-cli`):** Command-line profiler estimating effective bit-width, `Tokens/MW` throughput gains, and cooling power reductions.
- **Benchmarking Suite (`benchmarks/`):** Added single-layer roofline telemetry (`run_roofline.py`) and multi-layer Transformer fidelity evaluation (`transformer_eval.py`).
- **Architecture & Compiler Specs (`compiler/`, `hardware/`):** Published `biilaack-mlir` dialect lowering pipeline, CXL 3.1/DWDM optical interface parameters, and `BIILAACK-Edge` Hardware-in-the-Loop (HIL) validation criteria.
- **Interactive Walkthrough (`examples/walkthrough.ipynb`):** Added Jupyter notebook demonstrating adaptive quantization across mixed-entropy batches.
- **Governance & CI:** Configured automated `pytest` and smoke-test GitHub Actions workflow alongside evaluation licensing (`LICENSE`), `CONTRIBUTING.md`, and `SECURITY.md`.
