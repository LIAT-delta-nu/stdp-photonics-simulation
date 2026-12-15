VERBOSE = True
OUTDIR = "./out"

import numpy as np
import csv
from dataclasses import dataclass
from pathlib import Path
from argparse import ArgumentParser
if VERBOSE:
    import time

from stdp_photonics.config import toml_config, cli_config
import copy
# import devices.SOA_model_Li_2008 as soa
from stdp_photonics.devices import SoaSimulationParams, SoaSimulation
from stdp_photonics.devices.SOA_model_Li_2008 import soa_propagate_power, SoaSimulationResult
import stdp_photonics.signals.signals as signals
from stdp_photonics.plots import plot_carrier_density, plot_probe_gain_dB, plot_modal_gain_minus_alpha, plot_input_output, plot_2_pulses
from stdp_photonics.experiment_setup import add_args_to_parser, ExperimentSetup, load_simulation_results_from_dir_with_subruns
from stdp_photonics.results_manager import save_configs, save_soa_sim_result, create_processed_dir, save_pulse_measurements

# The configuration file/s must have 1 or more cases to be run.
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


@cli_config
@toml_config(section="soa_sim_params")
@dataclass
class TwoPulsesSoaSimulationParams(SoaSimulationParams):
    sim_type_name : str = "two_pulses"

    # Pulse_1
    pulse_1_wavelength: float = 1551e-9
    pulse_1_power_peak: float = 5e-3
    pulse_1_width: float = 65e-12
    pulse_1_t_peak: float = 200e-12
    pulse_1_forward : bool = True

    # Pulse_2
    pulse_2_wavelength: float = 1560e-9
    pulse_2_power_peak: float = 5e-3
    pulse_2_width: float = 65e-12
    pulse_2_t_peak: float = 300e-12
    pulse_2_forward : bool = True

    # Pump CW
    pump_cw_wavelength: float = 1580e-9
    pump_cw_power: float = 5e-3
    pump_cw_forward: bool = True

    @property
    def input_signals_forward_list(self):
        # Input signals
        ## Pulse 1
        signals_forward = []
        if self.pulse_1_forward:
            pulse_1_t_peak = self.pulse_1_t_peak
            pulse_1_power_peak = self.pulse_1_power_peak
            pulse_1_wavelength = self.pulse_1_wavelength
            pulse_1_width = self.pulse_1_width

            pulse_1_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
                signal_power=lambda t : signals.gaussian_pulse(
                    t,
                    power_peak=pulse_1_power_peak,
                    pulse_width=pulse_1_width,
                    t_peak=pulse_1_t_peak,
                ),
                spectral_position=pulse_1_wavelength
            )
            signals_forward.append(pulse_1_signal)

        ## Pulse 2
        if self.pulse_2_forward:
            pulse_2_t_peak = self.pulse_2_t_peak
            pulse_2_power_peak = self.pulse_2_power_peak
            pulse_2_wavelength = self.pulse_2_wavelength
            pulse_2_width = self.pulse_2_width

            pulse_2_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
                signal_power=lambda t : signals.gaussian_pulse(
                    t,
                    power_peak=pulse_2_power_peak,
                    pulse_width=pulse_2_width,
                    t_peak=pulse_2_t_peak,
                ),
                spectral_position=pulse_2_wavelength
            )
            signals_forward.append(pulse_2_signal)

        ## Pump CW
        if self.pump_cw_forward:
            pump_cw_power = self.pump_cw_power
            pump_cw_wavelength = self.pump_cw_wavelength
            pump_cw_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
                signal_power=lambda _ : pump_cw_power,
                spectral_position=pump_cw_wavelength
            )
            signals_forward.append(pump_cw_signal)

        return signals_forward

    @property
    def input_signals_backward_list(self):
        # Input signals
        ## Pulse 1
        signals_backward = []
        if not self.pulse_1_forward:
            pulse_1_t_peak = self.pulse_1_t_peak
            pulse_1_power_peak = self.pulse_1_power_peak
            pulse_1_wavelength = self.pulse_1_wavelength
            pulse_1_width = self.pulse_1_width

            pulse_1_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
                signal_power=lambda t : signals.gaussian_pulse(
                    t,
                    power_peak=pulse_1_power_peak,
                    pulse_width=pulse_1_width,
                    t_peak=pulse_1_t_peak,
                ),
                spectral_position=pulse_1_wavelength
            )
            signals_backward.append(pulse_1_signal)

        ## Pulse 2
        if not self.pulse_2_forward:
            pulse_2_t_peak = self.pulse_2_t_peak
            pulse_2_power_peak = self.pulse_2_power_peak
            pulse_2_wavelength = self.pulse_2_wavelength
            pulse_2_width = self.pulse_2_width

            pulse_2_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
                signal_power=lambda t : signals.gaussian_pulse(
                    t,
                    power_peak=pulse_2_power_peak,
                    pulse_width=pulse_2_width,
                    t_peak=pulse_2_t_peak,
                ),
                spectral_position=pulse_2_wavelength
            )
            signals_backward.append(pulse_2_signal)

        ## Pump CW
        if not self.pump_cw_forward:
            pump_cw_power = self.pump_cw_power
            pump_cw_wavelength = self.pump_cw_wavelength
            pump_cw_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
                signal_power=lambda _ : pump_cw_power,
                spectral_position=pump_cw_wavelength
            )
            signals_backward.append(pump_cw_signal)

        return signals_backward


def build_parser():
    parser = ArgumentParser()
    TwoPulsesSoaSimulationParams.add_cli_args_to_parser(parser)

    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--cases",
        type=str,
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--default-case",
        type=str,
        nargs="+",
        default=None,
    )
    parser.add_argument("--config-file", type=Path, default="./sim_configs/examples/two_pulses__example.toml")
    parser.add_argument("--soa-conditions-file", type=Path, default=None)
    parser.add_argument("--soa-material-file", type=Path, default=None)
    parser.add_argument("--soa-dims-file", type=Path, default=None)
    parser.add_argument("--sim-params-file", type=Path, default=None)

    return parser


def simulate(exp_setup: ExperimentSetup) -> dict[str, dict[str, SoaSimulationResult]]:

    results : dict[str, dict[str, SoaSimulationResult]] = {}
    save_dir = exp_setup.outdir / exp_setup.full_run_name

    for case in exp_setup.cases:
        if VERBOSE:
            print(case)

        # First, simulate SOA propagation of only the probe to find the initial condition of the main simulation
        # Second, do the main simulation (2 pulses) using use the steady state of the probe-only simulation 
        # as initial n(z) 

        soa_conditions = exp_setup.soa_conditions[case]
        soa_material = exp_setup.soa_material[case]
        soa_dims = exp_setup.soa_dims[case]
        sim_params_base = exp_setup.sim_params[case]

        case_save_dir = exp_setup.outdir / exp_setup.full_run_name / case 
        save_configs(soa_conditions, soa_material, soa_dims, sim_params_base, save_dir, case)
        save_configs(soa_conditions, soa_material, soa_dims, sim_params_base, case_save_dir, case)

        #########################################
        # Simulation to find initial condition  #
        #########################################

        sim_params_initial_condition = copy.copy(sim_params_base)
        sim_params_initial_condition.t_start = 0
        sim_params_initial_condition.t_end = 3e-3
        sim_params_initial_condition.pulse_1_power_peak = 0.0
        sim_params_initial_condition.pulse_2_power_peak = 0.0

        sim_initial_condition = SoaSimulation(
            soa_conditions=soa_conditions,
            soa_material=soa_material,
            soa_dims=soa_dims,
            sim_params=sim_params_initial_condition,
        )

        ## Simulate SOA propagation with probe and without inputs to find steady state n(z)
        result_sim_initial_condition = sim_initial_condition.run()

        #########################################
        # Main simulation                       #
        #########################################

        sim_params_main = copy.copy(sim_params_base)
        
        # Use steady state n(z) (without input signals) as initial condition for main simulation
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
        save_soa_sim_result(result_sim_main, save_dir=case_save_dir)

    return results

def process(exp_setup : ExperimentSetup, results : dict[str, list[SoaSimulationResult]]):

    for case in exp_setup.cases:
        if VERBOSE:
            print(case)
        case_save_dir = exp_setup.outdir / exp_setup.full_run_name / case 
        case_processed_save_dir = create_processed_dir(case_save_dir)

        #########################################
        # Processing simulation results         #
        #########################################

        # Calc. output
        soa_material = exp_setup.soa_material[case]
        sim_params_base = exp_setup.sim_params[case]
        spectrum = sim_params_base.spectrum
        result = results[case]
        n = result.n
        t_eval = result.t
        z = result.z
        power_forward_by_wavelength = result.P_forward      #[t, z, wavelength]
        power_backward_by_wavelength = result.P_backward    #[t, z, wavelength]

        input_power_forward_by_wavelength = power_forward_by_wavelength[:, 0, :]    #[t, wavelength]
        input_power_backward_by_wavelength = power_backward_by_wavelength[:, -1, :] #[t, wavelength]
        output_power_forward_by_wavelength = power_forward_by_wavelength[:, -1, :]  #[t, wavelength]
        output_power_backward_by_wavelength = power_backward_by_wavelength[:, 0, :] #[t, wavelength]

        input_power_forward = np.sum(input_power_forward_by_wavelength, axis=1)     # sum across spectrum to get total power
        input_power_backward = np.sum(input_power_backward_by_wavelength, axis=1)   # sum across spectrum to get total power
        output_power_forward = np.sum(output_power_forward_by_wavelength, axis=1)   # sum across spectrum to get total power
        output_power_backward = np.sum(output_power_backward_by_wavelength, axis=1) # sum across spectrum to get total power

        ## Filter input and output power in each pulses wavelength
        spectrum_index_pulse_1 = spectrum.get_index(sim_params_base.pulse_1_wavelength)
        spectrum_index_pulse_2 = spectrum.get_index(sim_params_base.pulse_2_wavelength)

        if sim_params_base.pulse_1_forward:
            output_power_pulse_1 = output_power_forward_by_wavelength[:,spectrum_index_pulse_1]
            input_power_pulse_1 = input_power_forward_by_wavelength[:,spectrum_index_pulse_1]
        else:
            output_power_pulse_1 = output_power_backward_by_wavelength[:,spectrum_index_pulse_1]
            input_power_pulse_1 = input_power_backward_by_wavelength[:,spectrum_index_pulse_1]
        
        if sim_params_base.pulse_2_forward:
            output_power_pulse_2 = output_power_forward_by_wavelength[:,spectrum_index_pulse_2]
            input_power_pulse_2 = input_power_forward_by_wavelength[:,spectrum_index_pulse_2]
        else:
            output_power_pulse_2 = output_power_backward_by_wavelength[:,spectrum_index_pulse_2]
            input_power_pulse_2 = input_power_backward_by_wavelength[:,spectrum_index_pulse_2]


        # ============================================================
        # Save num results
        # ============================================================

        np.savez(
            case_processed_save_dir / "n_sim_result.npz",
            t=t_eval,
            z=z,
            n=n,
        )
        np.savez(
            case_processed_save_dir / "input_and_output_powers.npz",
                t=t_eval,
                input_power_forward=input_power_forward,
                output_power_forward=output_power_forward,
                input_power_backward=input_power_backward,
                output_power_backward=output_power_backward,
                input_power_pulse_1=input_power_pulse_1,
                output_power_pulse_1=output_power_pulse_1,
                input_power_pulse_2=input_power_pulse_2,
                output_power_pulse_2=output_power_pulse_2,
        )
        np.savetxt(
            case_processed_save_dir / "n_sim_result.csv", 
            n,
            delimiter=',',
        )
        np.savetxt(
            case_processed_save_dir / "n_sim_result_t.csv", 
            t_eval,
            delimiter=',',
        )
        np.savetxt(
            case_processed_save_dir / "n_sim_result_z.csv", 
            z,
            delimiter=',',
        )
        data = np.block([
                arr[:, np.newaxis]
                for arr in (
                    t_eval,
                    input_power_forward,
                    output_power_forward,
                    input_power_backward,
                    output_power_backward,
                    input_power_pulse_1,
                    output_power_pulse_1,
                    input_power_pulse_2,
                    output_power_pulse_2,
                )
            ]
        )
        np.savetxt(
            case_processed_save_dir / "pulse_1_and_2_powers.csv",
            data,
            comments='',
            delimiter=',',
            header="t[s], Input power forward [W], Output power forward [W], Input power backward [W], Output power backward [W], Input power pulse 1 [W], Output power pulse 1 [W], Input power pulse 2 [W], Output power pulse 2 [W],"
        )

        input_pulse_1_measurements = signals.measure_pulse(input_power_pulse_1, t_eval)
        output_pulse_1_measurements = signals.measure_pulse(output_power_pulse_1, t_eval)
        input_pulse_2_measurements = signals.measure_pulse(input_power_pulse_2, t_eval)
        output_pulse_2_measurements = signals.measure_pulse(output_power_pulse_2, t_eval)
        
        single_run_pulse_measurements = {}
        single_run_pulse_measurements["input_pulse_1_measurements"] = input_pulse_1_measurements
        single_run_pulse_measurements["output_pulse_1_measurements"] = output_pulse_1_measurements
        single_run_pulse_measurements["input_pulse_2_measurements"] = input_pulse_2_measurements
        single_run_pulse_measurements["output_pulse_2_measurements"] = output_pulse_2_measurements

        save_pulse_measurements(
            pulse_measurements=single_run_pulse_measurements,
            save_dir=case_processed_save_dir,
            filename="P_pulses_input_output",
        )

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
            outfile=case_processed_save_dir / "modal_gain_minus_losses.svg",
        )

        ### Modal gain without losses ###
        plot_modal_gain_minus_alpha(
            n_min=np.min(n),
            n_max=np.max(n),
            wavelength_min=spectrum.min,
            wavelength_max=spectrum.max,
            modal_gain=soa_material.modal_gain,
            alpha = 0,
            outfile=case_processed_save_dir / "modal_gain.svg",
        )

        ### Carrier density ###
        plot_carrier_density(
            t_eval,
            z,
            n,
            outfile=case_processed_save_dir / "carrier_density.png",
        )

        # TODO: maybe add backward propagating probe?

        # ### Probe gain dB ###
        # plot_probe_gain_dB(
        #     t_eval, 
        #     probe_gain_dB=backward_gain_dB,
        #     pump_output=output_power_forward,
        #     show=False,
        #     outfile=save_dir / "probe_gain_dB.svg",
        # )

        ### Forward input and output ###

        plot_input_output(
            input=input_power_forward,
            output=output_power_forward,
            t=t_eval,
            title="Input and output (forward propagation)",
            figsize = (6.0, 4.0),
            outfile=case_processed_save_dir / "forward_input_output_total_power.svg",
        )

        ### Backward input and output ###

        plot_input_output(
            input=input_power_backward,
            output=output_power_backward,
            t=t_eval,
            title="Input and output (backward propagation)",
            figsize = (6.0, 4.0),
            outfile=case_processed_save_dir / "backward_input_output_total_power.svg",
        )

        ### Forward input and output (normalized) ###
        input_power_forward_max = np.max(input_power_forward)
        input_power_forward_normalized = input_power_forward/np.max(input_power_forward) if input_power_forward_max > 1e-18 else np.zeros_like(input_power_forward)

        plot_input_output(
            input=input_power_forward_normalized,
            output=output_power_forward/max(output_power_forward),
            t=t_eval,
            ylabel="Normalized power [a.u.]",
            title="Input and output (forward propagation)",
            figsize = (6.0, 4.0),
            outfile=case_processed_save_dir / "forward_input_output_total_power_normalized.svg",
        )

        ### Backward input and output (normalized) ###
        input_power_backward_max = np.max(input_power_backward)
        input_power_backward_normalized = input_power_backward/np.max(input_power_backward) if input_power_backward_max > 1e-18 else np.zeros_like(input_power_backward)

        plot_input_output(
            input=input_power_backward_normalized,
            output=output_power_backward/max(output_power_backward),
            t=t_eval,
            ylabel="Normalized power [a.u.]",
            title="Input and output (forward propagation)",
            figsize = (6.0, 4.0),
            outfile=case_processed_save_dir / "backward_input_output_total_power_normalized.svg",
        )

        ### Input and output filtered at pulses wavelengths ###
        plot_2_pulses(
            input_power_pulse_1=input_power_pulse_1,
            input_power_pulse_2=input_power_pulse_2,
            output_power_pulse_1=output_power_pulse_1,
            output_power_pulse_2=output_power_pulse_2,
            t=t_eval,
            figsize = (6.0, 4.0),
            outfile=case_processed_save_dir / "pulses_input_output.svg",
        )


def main():

    parser = ArgumentParser()
    add_args_to_parser(parser, TwoPulsesSoaSimulationParams, "./sim_configs/examples/two_pulses__example.toml")

    args = parser.parse_args()

    exp_setup = ExperimentSetup.from_args(args, TwoPulsesSoaSimulationParams)

    if exp_setup.sim_data_dir:
        results = load_simulation_results_from_dir_with_subruns(exp_setup.sim_data_dir)
        exp_setup.update_from_dir(TwoPulsesSoaSimulationParams)
    else:
        results = simulate(exp_setup)

    if exp_setup.process:
        process(exp_setup=exp_setup, results=results)


if __name__ == '__main__':
    main()