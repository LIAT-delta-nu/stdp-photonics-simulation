VERBOSE = True
OUTDIR = "./out"


import numpy as np
import matplotlib.pyplot as plt
import csv
from dataclasses import dataclass
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from argparse import ArgumentParser
if VERBOSE:
    import time

from stdp_photonics.config import toml_config, cli_config
import copy
from stdp_photonics.devices import (
    SoaSimulationParams, 
    SoaSimulation, 
    SoaSimulationResult, 
    soa_propagate_power
)
import stdp_photonics.signals.signals as signals
from stdp_photonics.spectrum.spectrum import DiscreteSpectrum
from stdp_photonics.plots import plot_carrier_density, plot_probe_gain_dB, plot_signal_output, plot_modal_gain_minus_alpha
from stdp_photonics.experiment_setup import ExperimentSetup, add_args_to_parser
from stdp_photonics.results_manager import save_configs, save_soa_sim_result

# Cases to be run (can be overriden through cli)
# Each case name corresponds to a toml table in a toml file with the follwing subtables:
# [soa_material]
# [soa_conditions]
# [soa_dims]
# [sim_params]

# For example, for cases=["case_a","case_b"] the toml structure should be:
# [case_a]
# [case_a.soa_conditions]
# ... (see SoaConditions dataclass for the values of this section)
# [case_a.soa_material]
# ... (see SoaMaterial dataclass for the values of this section)
# [case_a.soa_dims]
# ... (see SoaDimensions dataclass for the values of this section)
# [case_a.soa_sim_params]
# ... (see SinglePulseSoaGainSimulationParams dataclass for the values of this section)
CASES = [
    "case_a",
    "case_b", 
    "case_c", 
    "case_d",
]

@cli_config
@toml_config(section="soa_sim_params")
@dataclass
class PumpProbeSoaSimulationParams(SoaSimulationParams):
    sim_type_name : str = "pump_probe"

    # Pump
    pump_wavelength: float = 1551e-9
    pump_power_peak: float = 5e-3
    pump_pulse_width: float = 65e-12
    pump_t_peak: float = 200e-12

    # Probe
    probe_wavelength: float = 1580e-9
    probe_power: float = 40e-9

    @property
    def input_signals_forward_list(self):
        # Pump (forward)
        ## Note: local vars are used to force lambda to bind to the local vars by value and not to self by reference
        ## Therefore, if self.power_peak, self.pulse_width, etc. changes, the lambda stays the same
        pump_power_peak=self.pump_power_peak
        pump_pulse_width=self.pump_pulse_width
        pump_t_peak=self.pump_t_peak
        pump_wavelength=self.pump_wavelength
        pump_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
            signal_power=lambda t : signals.gaussian_pulse(
                t,
                power_peak=pump_power_peak,
                pulse_width=pump_pulse_width,
                t_peak=pump_t_peak,
            ),
            spectral_position=pump_wavelength
        )
        return [pump_signal]

    @property
    def input_signals_backward_list(self):
        # Probe (backwards)
        ## Note: local vars are used to force lambda to bind to the local vars by value and not to self by reference
        ## Therefore, if self.probe_power, etc. changes, the lambda stays the same
        probe_power=self.probe_power
        pump_wavelength=self.pump_wavelength
        probe_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
            signal_power=lambda _ : probe_power,
            spectral_position=pump_wavelength
        )
        return [probe_signal]

def simulate(exp_setup : ExperimentSetup):
    
    results : dict[str, dict[str, SoaSimulationResult]] = {}

    for case in exp_setup.cases:
        if VERBOSE:
            print(case)

        # First, simulate SOA propagation of only the probe to find the initial condition of the main simulation
        # Second, do the main simulation (pump and probe) using use the steady state of the probe-only simulation 
        # as initial n(z) 

        soa_conditions = exp_setup.soa_conditions[case]
        soa_material = exp_setup.soa_material[case]
        soa_dims = exp_setup.soa_dims[case]
        sim_params_base = exp_setup.sim_params[case]

        save_dir = Path(OUTDIR) / exp_setup.full_run_name / case 
        save_configs(soa_conditions, soa_material, soa_dims, sim_params_base, save_dir)

        #########################################
        # Simulation to find initial condition  #
        #########################################

        sim_params_initial_condition = copy.copy(sim_params_base)
        sim_params_initial_condition.t_start = 0
        sim_params_initial_condition.t_end = 3e-3
        sim_params_initial_condition.pump_power_peak = 0.0

        sim_initial_condition = SoaSimulation(
            sim_params=sim_params_initial_condition,
            soa_conditions=soa_conditions,
            soa_material=soa_material,
            soa_dims=soa_dims,
        )

        ## Simulate SOA propagation with probe and without pump to find steady state n(z)
        result_sim_initial_condition = sim_initial_condition.run()

        #########################################
        # Main simulation                       #
        #########################################

        sim_params_main = copy.copy(sim_params_base)
        
        # Use steady state n(z) (with pump and without probe) as initial condition for main simulation
        sim_params_main.n_initial = result_sim_initial_condition.n[:, -1]

        sim_main = SoaSimulation(
            sim_params=sim_params_main,
            soa_conditions=soa_conditions,
            soa_material=soa_material,
            soa_dims=soa_dims,
        )
        
        # Run main simulation
        result_sim_main = sim_main.run()
        results[case] = result_sim_main
        save_soa_sim_result(result_sim_main, save_dir=save_dir)

    return results

def main():

    parser = ArgumentParser()
    add_args_to_parser(parser, PumpProbeSoaSimulationParams, "./sim_configs/SOA_simulation_Li_2008_pump_probe_example.toml")

    args = parser.parse_args()

    exp_setup = ExperimentSetup.from_args(args, PumpProbeSoaSimulationParams, CASES)

    results = simulate(exp_setup)
    process(exp_setup, results)


def process(exp_setup : ExperimentSetup, results : dict[str, list[SoaSimulationResult]]):

    for case in exp_setup.cases:
        if VERBOSE:
            print(case)

        #########################################
        # Processing simulation results         #
        #########################################

        result = results[case]
        n = result.n
        t_eval = result.t
        z = result.z
        power_forward_by_wavelength = result.P_forward      #[t, z, wavelength]
        power_backward_by_wavelength = result.P_backward    #[t, z, wavelength]

        soa_conditions = exp_setup.soa_conditions[case]
        soa_material = exp_setup.soa_material[case]
        soa_dims = exp_setup.soa_dims[case]
        sim_params_base = exp_setup.sim_params[case]
        spectrum : DiscreteSpectrum = sim_params_base.spectrum

        probe_spectrum_idx = spectrum.get_index(sim_params_base.probe_wavelength)
        pump_spectrum_idx = spectrum.get_index(sim_params_base.pump_wavelength)

        probe_signal = power_backward_by_wavelength[:, -1, probe_spectrum_idx]  # probe is propagated backwards
        probe_output_power = power_backward_by_wavelength[:, 0, probe_spectrum_idx]

        pump_signal = power_forward_by_wavelength[:, 0, pump_spectrum_idx]     # pump is propagated forwards
        pump_output_power = power_forward_by_wavelength[:, -1, pump_spectrum_idx]     # pump is propagated forwards


        ## Probe input power and gain
        probe_input_power = probe_signal
        probe_gain_dB = np.array([10*np.log10(p_out/p_in) for p_out, p_in in zip(probe_output_power, probe_input_power)])

        ## Pump input power
        pump_input_power = pump_signal

        pump_input_measurements = signals.measure_pulse(pump_input_power, t_eval)
        pump_output_measurements = signals.measure_pulse(pump_output_power, t_eval)

        # ============================================================
        # Save configs
        # ============================================================
        save_dir = Path(OUTDIR) / exp_setup.full_run_name / str(case)
        save_dir.mkdir(parents=True, exist_ok=True)

        save_dir = Path(OUTDIR) / exp_setup.full_run_name / case 
        save_configs(soa_conditions, soa_material, soa_dims, sim_params_base, save_dir)

        # ============================================================
        # Save num results
        # ============================================================

        np.savez(
            save_dir / "n_sim_result.npz",
            t=t_eval,
            z=z,
            n=n,
        )
        np.savez(
            save_dir / "pump_and_probe_powers_and_gain.csv",
                t=t_eval,
                pump_input_power_W=pump_input_power,
                pump_output_power_W=pump_output_power,
                probe_input_power_W=probe_input_power,
                probe_output_power_W=probe_output_power,
                probe_gain_dB=probe_gain_dB,
        )
        np.savetxt(
            save_dir / "n.csv", 
            n,
            delimiter=',',
        )
        data = np.block([
                arr[:, np.newaxis]
                for arr in (
                    t_eval,
                    pump_input_power,
                    pump_output_power,
                    probe_input_power,
                    probe_output_power,
                    probe_gain_dB,
                )
            ]
        )
        np.savetxt(
            save_dir / "pump_and_probe_powers_and_gain.csv",
            data,
            comments='',
            delimiter=',',
            header="t[s], Pump input power [W], Pump output power [W], Probe input power [W], Probe output power [W], Probe gain [dB]"
        )

        pump_input_measurements["name"] = "input"
        pump_output_measurements["name"] = "output"

        pump_measurements = [
            pump_input_measurements,
            pump_output_measurements,
        ]

        with open(save_dir / "pump_pulse_info.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=pump_measurements[0].keys())
            writer.writeheader()
            writer.writerows(pump_measurements)

        # ============================================================
        # Create and save plots
        # ============================================================
        ### Modal gain - losses ###
        plot_modal_gain_minus_alpha(
            n_min=np.min(n),
            n_max=np.max(n),
            wavelength_min=spectrum.min,
            wavelength_max=spectrum.max,
            modal_gain=soa_material.modal_gain,
            alpha = soa_material.alpha,
            outfile=save_dir / "modal_gain_minus_losses.svg",
        )

        ### Modal gain - losses ###
        plot_modal_gain_minus_alpha(
            n_min=np.min(n),
            n_max=np.max(n),
            wavelength_min=spectrum.min,
            wavelength_max=spectrum.max,
            modal_gain=soa_material.modal_gain,
            alpha = 0,
            title="gm(n,λ)",
            outfile=save_dir / "modal_gain.svg",
        )

        ### Carrier desity ###
        plot_carrier_density(
            t_eval,
            z,
            n,
            outfile=save_dir / "carrier_density.png",
        )

        ### Probe gain dB ###
        plot_probe_gain_dB(
            t_eval, 
            probe_gain_dB=probe_gain_dB,
            signal_power_input=pump_input_power,
            signal_power_output=pump_output_power,
            show=False,
            outfile=save_dir / "probe_gain_dB.svg",
        )

        ### Pump input and output ###
        _, ax = plot_signal_output(
            t_eval,
            pump_input_power,
            label="Input",
            # outfile=save_dir / "pump_input_output.svg",
            show=False,
        )

        plot_signal_output(
            t_eval,
            pump_output_power,
            ax=ax,
            label="Output",
            title="Pump signal",
            outfile=save_dir / "pump_input_output.svg",
            show=False,
        )

        ### Pump input and output (normalized) ###
        _, ax = plot_signal_output(
            t_eval,
            pump_input_power/max(pump_input_power),
            label="Input",
            title="Pump signal",
            # outfile=save_dir / "pump_input_output.svg",
            show=False,
        )
        plot_signal_output(
            t_eval,
            pump_output_power/max(pump_output_power),
            ax=ax,
            label="Output",
            ylabel="Normalized power [a.u.]",
            outfile=save_dir / "pump_input_output_normalized.svg",
            show=False,
        )


if __name__ == '__main__':
    main()