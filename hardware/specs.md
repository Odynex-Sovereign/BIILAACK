# BIILAACK Hardware & Interconnect Specifications (Target Architecture)

## Compute-in-Memory (3D-CIM) Fabric
* **Process Node Target:** 3nm / 2nm logic base die hybrid-bonded to stacked memory dies
* **Supported Native Precisions:** 1.58-bit (Ternary), INT4, FP8 (E4M3/E5M2), FP16
* **Weight Stationary Mapping:** Zero-copy bitcell execution eliminates HBM-to-SRAM weight fetch energy

## Coherent Memory & Optical Interconnects
* **Coherence Protocol:** Hardware-managed CXL 3.1 (`CXL.cache` & `CXL.mem`) across local SRAM, 3D-HBM, and pooled fabric memory
* **Optical Link:** Bidirectional Co-Packaged Optics (CPO) with Dense Wavelength Division Multiplexing (DWDM)
* **Thermal-Aware Routing:** Sub-microsecond packet rerouting controlled by on-die RISC-V `ThermalRouter()` firmware

## Edge Variant (`BIILAACK-Edge`)
* **Power Harvesting:** High-efficiency Gallium Arsenide (GaAs) multi-junction solar array interface
* **Thermal Management:** Solid-state magneto-acoustic ferrofluid heat-exchange loop (zero mechanical pumps)
