import math
import torch
import torch.nn as nn
from .compiler import BiilaackCompiledModel

class ThermalOpticalCoSimulator(BiilaackCompiledModel):
    def __init__(
        self,
        model: nn.Module,
        precision: str = "adaptive-auto",
        coherent_pool: bool = True,
        ambient_temp_c: float = 25.0,
        optical_drift_threshold_c: float = 42.0,
        adc_noise_sigma: float = 0.015,
    ):
        super().__init__(model, precision=precision, coherent_pool=coherent_pool)
        self.die_temp_c = ambient_temp_c
        self.ambient_temp_c = ambient_temp_c
        self.optical_drift_threshold_c = optical_drift_threshold_c
        self.adc_noise_sigma = adc_noise_sigma
        self.telemetry["die_temp_history_c"] = list()
        self.telemetry["optical_reroutes"] = 0

    def _inject_analog_cim_noise(self, tensor: torch.Tensor, bits: float) -> torch.Tensor:
        if bits >= 16.0:
            return tensor
        # Simulate mixed-signal bitcell and ADC thermal noise
        noise = torch.randn_like(tensor) * self.adc_noise_sigma * (bits / 8.0)
        return tensor + noise

    def _update_thermal_optical_state(self, energy_ratio: float) -> bool:
        # Heat generation proportional to active compute energy; ferrofluid loop dissipates excess
        heat_delta = energy_ratio * 14.0
        cooling_dissipation = (self.die_temp_c - self.ambient_temp_c) * 0.35
        self.die_temp_c = round(self.die_temp_c + heat_delta - cooling_dissipation, 2)
        self.telemetry["die_temp_history_c"].append(self.die_temp_c)

        # RISC-V ThermalRouter() diverts DWDM wavelength channels before thermal drift
        if self.die_temp_c >= self.optical_drift_threshold_c:
            self.telemetry["optical_reroutes"] += 1
            self.die_temp_c = round(self.die_temp_c - 3.5, 2)
            return True
        return False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        entropy = self._estimate_entropy(x)
        bits = self._select_bitwidth(entropy)
        q_x = self._fake_quantize(x, bits)
        analog_x = self._inject_analog_cim_noise(q_x, bits)

        token_count = x.size(0) if x.ndim > 1 else 1
        energy_ratio = (bits / 16.0) * 0.25
        self._update_thermal_optical_state(energy_ratio)

        self.telemetry["tokens_processed"] += token_count
        self.telemetry["precision_bits_used"].append(bits)
        self.telemetry["estimated_energy_ratio"].append(energy_ratio)
        return self.model(analog_x)
