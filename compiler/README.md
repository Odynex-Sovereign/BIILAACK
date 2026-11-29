# `biilaack-mlir` Compiler Architecture

`biilaack-mlir` lowers high-level tensor graphs (PyTorch, JAX, ONNX) into hybrid execution schedules across **3D-CIM arrays** and **RISC-V control cores**.

## Lowering Pipeline
1. **Frontend Ingestion (`torch-mlir` / `StableHLO`):** Captures static model weights and dynamic KV-cache allocations.
2. **Graph Partitioning (`--biilaack-partition-cim`):** Separates stationary matrix-multiply ops (`linalg.matmul`) for in-memory bitcell mapping from dynamic nonlinear ops (`softmax`, `silu`) routed to the on-die vector units.
3. **Entropy Instrumentation (`--biilaack-inject-entropy-probes`):** Inserts lightweight activation telemetry hooks prior to linear projections to drive runtime bit-width scaling (`1.58-bit` to `FP16`).
4. **Coherent Memory & Optical Lowering (`--biilaack-lower-cxl-opt`):** Maps cross-node tensor slices into the unified CXL 3.1 / DWDM optical address space.

## Custom Dialect Operations (`!biilaack`)

| Op Name | Operands | Description |
| :--- | :--- | :--- |
| `biilaack.cim_matmul` | `%act`, `%weight_tile`, `%precision_hint` | Executes mixed-signal MAC directly inside 3D-stacked memory banks. |
| `biilaack.entropy_gate` | `%activation_tensor` | Computes token entropy and emits dynamic precision control signals to RISC-V firmware. |
| `biilaack.optical_allreduce` | `%shard`, `%thermal_route_id` | Dispatches zero-copy tensor reductions over bidirectional DWDM silicon photonics. |
