VERBOSE = True
OUTDIR = "./out"

import numpy as np
from dataclasses import dataclass
from collections.abc import Callable
from argparse import ArgumentParser
if VERBOSE:
    import time

from stdp_photonics.config import toml_config, cli_config
import copy
# import devices.SOA_model_Li_2008 as soa
from stdp_photonics.devices import SoaSimulationParams, SoaSimulation
from stdp_photonics.devices.SOA_model_Li_2008 import SoaSimulationResult
from stdp_photonics.signals import signals
from stdp_photonics.spectrum import DiscreteSpectrum
from stdp_photonics.plots import (
    plot_carrier_density, 
    plot_probe_gain_dB, 
    plot_modal_gain_minus_alpha, 
    plot_input_output, 
    plot_2_pulses, 
    plot_energy_vs_delta_t, 
    plot_peak_power_vs_delta_t,
    plot_filtered_pulse_delta_t_sweep,
    n_span_annotation,
    wavelength_annotation,
)
from stdp_photonics.experiment_setup import add_args_to_parser, ExperimentSetup, load_simulation_results_from_dir_with_subruns_multiple_soas
from stdp_photonics.results_manager import save_configs, save_soa_sim_result, create_processed_dir, save_pulse_measurements

# The configuration file/s must have 1 or more cases to be run.
# Each case name corresponds to a toml table in a toml file with the follwing subtables:
# [soa_material]
# [soa_conditions.soa_0]      (Conditions for 1st SOA)
# [soa_conditions.soa_1]   (Conditions for 2nd SOA)
# [soa_dims]
# [sim_params]

# For example, for cases=["case_a","case_b"] the toml structure should be:
# [case_a]
# [case_a.soa_conditions.soa_0]
# ... (see SoaConditions dataclass for the values of this section)
# [case_a.soa_conditions.soa_1]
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
class TwoSoasSweepSoaSimulationParams(SoaSimulationParams):
    sim_type_name : str = "two_soas_sweep"

    # Pulse_1
    pulse_1_wavelength: float = 1551e-9
    pulse_1_power_peak: tuple[float, ...] = (5e-3, 5e-3)
    pulse_1_width: float = 65e-12
    pulse_1_t_peak: float = 200e-12
    pulse_1_forward : bool = True

    # Pulse_2
    pulse_2_wavelength: float = 1560e-9
    pulse_2_power_peak: tuple[float, ...] = (5e-3, 5e-3)
    pulse_2_width: float = 65e-12
    pulse_2_forward : bool = True
    pulse_2_t_peak_min : float = 100e-12
    pulse_2_t_peak_max : float = 400e-12
    pulse_2_t_peak_N : int = 4
    
    # Pump CW
    pump_cw_wavelength: float = 1580e-9
    pump_cw_power: tuple[float, ...] = (5e-3, 5e-3)
    pump_cw_forward: bool = True

    soa_names : tuple[str, ...] = ("soa_0", "soa_1")
    soa_pulse_output_index : tuple[str, ...] = ("1", "2")

    i : int = 0 # sweep iteration. This determines the time of the 2 pulse
                # Example: current_iteration_pulse_2_t_peak = self.pulse_2_t_peak_sweep[self.i]

    j: int = 0  # SOA index This determines which SOA is described by this instance.
                # Example: current_soa_name = self.soa_names[self.j]
    
    @property
    def pulse_2_t_peak_sweep(self):
        return np.linspace(
            self.pulse_2_t_peak_min,
            self.pulse_2_t_peak_max,
            self.pulse_2_t_peak_N,
        )

    @property
    def pulse_2_t_peak(self):
        return self.pulse_2_t_peak_sweep[self.i]

    @property
    def input_signals_forward_list(self) -> list[Callable[[float], np.ndarray]]:
        # Input signals
        ## Pulse 1
        signals_forward = []
        if self.pulse_1_forward:
            pulse_1_t_peak = self.pulse_1_t_peak
            pulse_1_power_peak = self.pulse_1_power_peak[self.j]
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
            pulse_2_power_peak = self.pulse_2_power_peak[self.j]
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
    def input_signals_backward_list(self) -> list[Callable[[float], np.ndarray]]:
        # Input signals
        signals_backward = []
        ## Pulse 1
        if not self.pulse_1_forward:
            pulse_1_t_peak = self.pulse_1_t_peak
            pulse_1_power_peak = self.pulse_1_power_peak[self.j]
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
            pulse_2_power_peak = self.pulse_2_power_peak[self.j]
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
            pump_cw_power = self.pump_cw_power[self.j]
            pump_cw_wavelength = self.pump_cw_wavelength
            pump_cw_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
                signal_power=lambda _ : pump_cw_power,
                spectral_position=pump_cw_wavelength
            )
            signals_backward.append(pump_cw_signal)

        return signals_backward


def simulate(exp_setup : ExperimentSetup) -> dict[str, dict[str, dict[str,SoaSimulationResult]]]:
    if VERBOSE:
        print(f"\n\n********* SIMULATION START *********\n\n")

    results : dict[str, dict[str, dict[str,SoaSimulationResult]]] = {}
    
    save_dir = exp_setup.outdir / exp_setup.full_run_name 
    for case in exp_setup.cases:
        if VERBOSE:
            print(f"= Simulating {case}")

        results[case] = {}

        soa_conditions_all = exp_setup.soa_conditions[case]
        soa_material = exp_setup.soa_material[case]
        soa_dims = exp_setup.soa_dims[case]
        sim_params_base = exp_setup.sim_params[case]

        case_save_dir = exp_setup.outdir / exp_setup.full_run_name / case 
        save_configs(soa_conditions_all, soa_material, soa_dims, sim_params_base, save_dir, case)
        save_configs(soa_conditions_all, soa_material, soa_dims, sim_params_base, case_save_dir, case)

        #########################################
        # Simulation to find initial condition  #
        #########################################
        
        for j, (soa_name, soa_conditions) in enumerate(soa_conditions_all.items()):
            if VERBOSE:
                print(f"== {soa_name}: Initial condition")
            sim_params_for_init_cond : TwoSoasSweepSoaSimulationParams = copy.copy(sim_params_base)
            sim_params_for_init_cond.t_start = 0
            sim_params_for_init_cond.t_end = 3e-3
            sim_params_for_init_cond.pulse_1_power_peak = (0.0,) * len(sim_params_base.pulse_1_power_peak)
            sim_params_for_init_cond.pulse_2_power_peak = (0.0,) * len(sim_params_base.pulse_2_power_peak)
            sim_params_for_init_cond.j = j

            sim_for_init_cond : SoaSimulation = SoaSimulation(
                sim_params=sim_params_for_init_cond,
                soa_conditions=soa_conditions,
                soa_material=soa_material,
                soa_dims=soa_dims,
            )

            ## Simulate SOA propagation with probe and without pump to find steady state n(z)
            result_sim_for_init_cond = sim_for_init_cond.run()

            ##################################################
            # Run main simulations                           #
            ##################################################

            if VERBOSE:
                print(f"== {soa_name}: Main simulations")

            for i in range(sim_params_base.pulse_2_t_peak_N):
                single_run_name = str(i)
                results[case].setdefault(single_run_name, {})
                # for soa_name, soa_conditions in soa_conditions_all.items():
                if VERBOSE:
                    print(f"=== Main simulation {i+1}/{sim_params_base.pulse_2_t_peak_N} -- {soa_name}")
                sim_params_main = copy.copy(sim_params_base)
                sim_params_main.i = i
                sim_params_main.j = j

                # Use steady state n(z) (without input signals) as initial condition for main simulation
                sim_params_main.n_initial = result_sim_for_init_cond.n[:, -1]

                # Run main simulation
                sim_main = SoaSimulation(
                    sim_params=sim_params_main,
                    soa_conditions=soa_conditions,
                    soa_material=soa_material,
                    soa_dims=soa_dims,
                )
                sim_result_main = sim_main.run(max_step=150e-12)    # max_step to avoid the solver skipping the pulse

                results[case][single_run_name][soa_name] = sim_result_main

                ##################################################
                # Save and return simulation results             #
                ##################################################

                single_run_save_dir = exp_setup.outdir / exp_setup.full_run_name / case / single_run_name
                single_run_save_dir.mkdir(parents=True, exist_ok=True)
                save_soa_sim_result(sim_result_main, save_dir=single_run_save_dir, filename=f"{soa_name}_soa_sim_results.npz")
                
    if VERBOSE:
        print(f"\n\n********* SIMULATION END *********\n\n")
    return results


def process(exp_setup : ExperimentSetup, results :  dict[str, dict[str, dict[str,SoaSimulationResult]]]):
    img_ext = exp_setup.img_out_type
    rasterized = exp_setup.img_out_raster
    
    if VERBOSE:
        print(f"\n\n********* PROCESSING START *********\n\n")

    for case, case_results in results.items():
        if VERBOSE:
            print(f"= Processing {case}: block A")
            start_a = time.perf_counter()

        ##############################################################
        # Processing and saving each simulation results separately   #
        ##############################################################
        # ___results_sim_main_sweep : list[TwoPulsesSoaSimulationResults] = []
        # soa_conditions = exp_setup.soa_conditions[case]
        soa_material = exp_setup.soa_material[case]
        # soa_dims = exp_setup.soa_dims[case]
        sim_params_base = exp_setup.sim_params[case]
        spectrum : DiscreteSpectrum = sim_params_base.spectrum
        pulse_1_spectrum_idx = spectrum.get_index(sim_params_base.pulse_1_wavelength)
        pulse_2_spectrum_idx = spectrum.get_index(sim_params_base.pulse_2_wavelength)

        case_pulse_measurements : dict[str, dict[str, dict[str, float]]] = {}    # case_pulse_measurements[single_run_name][pulse_name][measurement]
        case_pulse_powers : dict[str, dict[str,np.ndarray]] = {}                 # case_pulse_powers[single_run_name][pulse_signal_name]
        case_t : dict[str, dict[str, np.ndarray]] = {}                                       # case_t[single_run_name]

        case_save_dir = exp_setup.outdir / exp_setup.full_run_name / case

        ##################################################
        # Processing and saving each sweep iteration    #
        ##################################################

        for i, (single_run_name, single_run_results) in enumerate(case_results.items()):
            sim_params = copy.copy(sim_params_base)
            sim_params.i = i
            single_run_processed_save_dir = create_processed_dir(case_save_dir / single_run_name)
            single_run_processed_save_dir.mkdir(parents=True, exist_ok=True)
            
            single_run_pulse_measurements = {}
            case_t[single_run_name] = {}
            case_pulse_powers[single_run_name] = {}

            for soa_name, result in single_run_results.items():
                if VERBOSE:
                    print(f"== Processing simulation {i+1}/{sim_params_base.pulse_2_t_peak_N} --- {soa_name}")
                ###
                # Get SOA power (forward and backward) for all t, z, and wavelength:
                ###
            
                n = result.n
                t_eval = result.t
                z = result.z
                power_forward_by_wavelength = result.P_forward      #[t, z, wavelength]
                power_backward_by_wavelength = result.P_backward    #[t, z, wavelength]

                case_t[single_run_name][soa_name] = t_eval

                ###
                # Calc. and save pulse measurements
                ###

                ## Calc. measurements
                if sim_params.pulse_1_forward:
                    input_power_pulse_1 = power_forward_by_wavelength[:,0,pulse_1_spectrum_idx]
                    output_power_pulse_1 = power_forward_by_wavelength[:,-1,pulse_1_spectrum_idx]
                else:
                    input_power_pulse_1 = power_backward_by_wavelength[:,-1,pulse_1_spectrum_idx]
                    output_power_pulse_1 = power_backward_by_wavelength[:,0,pulse_1_spectrum_idx]

                if sim_params.pulse_2_forward:
                    input_power_pulse_2 = power_forward_by_wavelength[:,0,pulse_2_spectrum_idx]
                    output_power_pulse_2 = power_forward_by_wavelength[:,-1,pulse_2_spectrum_idx]
                else:
                    input_power_pulse_2 = power_backward_by_wavelength[:,-1,pulse_2_spectrum_idx]
                    output_power_pulse_2 = power_backward_by_wavelength[:,0,pulse_2_spectrum_idx]

                case_pulse_powers[single_run_name][f"{soa_name}_input_power_pulse_1"] = input_power_pulse_1
                case_pulse_powers[single_run_name][f"{soa_name}_output_power_pulse_1"] = output_power_pulse_1
                case_pulse_powers[single_run_name][f"{soa_name}_input_power_pulse_2"] = input_power_pulse_2
                case_pulse_powers[single_run_name][f"{soa_name}_output_power_pulse_2"] = output_power_pulse_2

                input_pulse_1_measurements = signals.measure_pulse(input_power_pulse_1, t_eval)
                output_pulse_1_measurements = signals.measure_pulse(output_power_pulse_1, t_eval)
                input_pulse_2_measurements = signals.measure_pulse(input_power_pulse_2, t_eval)
                output_pulse_2_measurements = signals.measure_pulse(output_power_pulse_2, t_eval)
            
                single_run_pulse_measurements[f"{soa_name}_input_pulse_1_measurements"] = input_pulse_1_measurements
                single_run_pulse_measurements[f"{soa_name}_output_pulse_1_measurements"] = output_pulse_1_measurements
                single_run_pulse_measurements[f"{soa_name}_input_pulse_2_measurements"] = input_pulse_2_measurements
                single_run_pulse_measurements[f"{soa_name}_output_pulse_2_measurements"] = output_pulse_2_measurements

                ## Plot and save
                plot_2_pulses(
                    input_power_pulse_1=input_power_pulse_1,
                    input_power_pulse_2=input_power_pulse_2,
                    output_power_pulse_1=output_power_pulse_1,
                    output_power_pulse_2=output_power_pulse_2,
                    t=t_eval,
                    rasterized=rasterized,
                    outfile=single_run_processed_save_dir / f"{soa_name}_pulses_input_output.{img_ext}",
                )

                ###
                # Calc. and save SOA input and output (forward, backward) for all t:
                ###

                input_power_forward_by_wavelength = power_forward_by_wavelength[:,0,:]      #[t, wavelength]
                output_power_forward_by_wavelength = power_forward_by_wavelength[:,-1,:]    #[t, wavelength]
                input_power_backward_by_wavelength = power_backward_by_wavelength[:,-1,:]   #[t, wavelength]
                output_power_backward_by_wavelength = power_backward_by_wavelength[:,0,:]   #[t, wavelength]

                input_power_forward = np.sum(input_power_forward_by_wavelength, axis=1)     #[t]
                output_power_forward = np.sum(output_power_forward_by_wavelength, axis=1)   #[t]
                input_power_backward = np.sum(input_power_backward_by_wavelength, axis=1)   #[t]
                output_power_backward = np.sum(output_power_backward_by_wavelength, axis=1) #[t]

                # Plot and save input and output power signals
                plot_input_output(
                    input=input_power_forward,
                    output=output_power_forward,
                    t=t_eval,
                    rasterized=rasterized,
                    title="Input and output (forward propagation)",
                    outfile=single_run_processed_save_dir / f"{soa_name}_power_forward_propagation.{img_ext}",
                )
                plot_input_output(
                    input=input_power_backward,
                    output=output_power_backward,
                    t=t_eval,
                    rasterized=rasterized,
                    title="Input and output (backward propagation)",
                    outfile = single_run_processed_save_dir / f"{soa_name}_power_backward_propagation.{img_ext}",
                )

                # Plot and save input and output power signals (normalized)
                input_power_forward_max = np.max(input_power_forward)
                input_power_forward_normalized = input_power_forward/np.max(input_power_forward) if input_power_forward_max > 1e-18 else np.zeros_like(input_power_forward)
                input_power_backward_max = np.max(input_power_backward)
                input_power_backward_normalized = input_power_backward/np.max(input_power_backward) if input_power_backward_max > 1e-18 else np.zeros_like(input_power_backward)

                plot_input_output(
                    input=input_power_forward_normalized,
                    output=output_power_forward/np.max(output_power_forward),
                    t=t_eval,
                    ylabel="Normalized power [a.u.]",
                    rasterized=rasterized,
                    title=f"{soa_name}: Normalized input and output (forward propagation)",
                    outfile=single_run_processed_save_dir / f"{soa_name}_power_forward_propagation_normalized.{img_ext}",
                )
                plot_input_output(
                    input=input_power_backward_normalized,
                    output=output_power_backward/np.max(output_power_backward),
                    t=t_eval,
                    ylabel="Normalized power [a.u.]",
                    rasterized=rasterized,
                    title=f"{soa_name}: Normalized input and output (backward propagation)",
                    outfile = single_run_processed_save_dir / f"{soa_name}_power_backward_propagation_normalized.{img_ext}",
                )

                ###
                # Carrier density
                ###
                plot_carrier_density(
                    t_eval,
                    z,
                    n,
                    outfile=single_run_processed_save_dir / f"{soa_name}_carrier_density.png",
                )

            case_pulse_measurements[single_run_name] = single_run_pulse_measurements
            
            ## Save measurements
            save_pulse_measurements(
                pulse_measurements=single_run_pulse_measurements,
                save_dir=single_run_processed_save_dir,
                filename="P_pulses_input_output",
            )

        if VERBOSE:
            stop_a = time.perf_counter()
            print(f"{case} block A execution time: {stop_a - start_a} s.")

        ##################################################
        # Processing and saving sweep results combined   #
        ##################################################

        if VERBOSE:
            print(f"= Processing {case}: block B")
            start_b = time.perf_counter()

        case_processed_save_dir = create_processed_dir(case_save_dir)
        case_processed_save_dir.mkdir(parents=True, exist_ok=True)
        
        sim_params = copy.copy(sim_params_base)
        for j, (soa_name, result) in enumerate(single_run_results.items()):
            if VERBOSE:
                print(f"Processing {soa_name}...")
            sim_params.j = j
            energies_pulse_2 = [v[f"{soa_name}_output_pulse_2_measurements"]["energy"] for v in case_pulse_measurements.values()]
            peak_powers_pulse_2 = [v[f"{soa_name}_output_pulse_2_measurements"]["P_peak"] for v in case_pulse_measurements.values()]
            delta_t_peaks = sim_params_base.pulse_2_t_peak_sweep - sim_params_base.pulse_1_t_peak

            plot_energy_vs_delta_t(
                energy=energies_pulse_2, 
                delta_t=delta_t_peaks,
                outfile=case_processed_save_dir / f"{soa_name}_energy_vs_delta_t.{img_ext}"
            )

            plot_peak_power_vs_delta_t(
                peak_power=peak_powers_pulse_2, 
                delta_t=delta_t_peaks,
                outfile=case_processed_save_dir / f"{soa_name}_peak_power_vs_delta_t.{img_ext}"
            )

            # Get the result of the first iteration of the current case and the current soa
            result = list(case_results.values())[0][soa_name]

            n = result.n

            # t_peaks_filtered_blocked = sim_params_base.pulse_2_t_peak_sweep  if sim_params.soa_pulse_output_index[sim_params.j] == "1" else np.full_like(sim_params_base.pulse_2_t_peak_sweep, sim_params_base.pulse_1_t_peak)
            ts = [t[soa_name] for t in case_t.values()]
            output_pulse_pass_powers = [v[f"{soa_name}_output_power_pulse_{sim_params.soa_pulse_output_index[sim_params.j]}"] for v in case_pulse_powers.values()]
            t_peaks_2 = sim_params_base.pulse_2_t_peak_sweep
            t_peaks_1 = np.full_like(t_peaks_2, sim_params_base.pulse_1_t_peak)
            pulse_id_pass = sim_params.soa_pulse_output_index[sim_params.j]
            pulse_id_blocked = "2" if pulse_id_pass == "1" else "1"

            plot_filtered_pulse_delta_t_sweep(
                ts=ts, 
                output_pulse_pass_powers=output_pulse_pass_powers,
                t_peaks_1=t_peaks_1,
                t_peaks_2=t_peaks_2,
                pulse_id_pass=pulse_id_pass,
                figsize=(6.0, 4.0),
                xlabel = f"t - t_{pulse_id_blocked}",
                rasterized=rasterized,
                outfile=case_processed_save_dir / f"{soa_name}_2_pulses_sweep.{img_ext}"
            )

            # Modal gain and loss
            n_ss_annotation = n_span_annotation(np.min(n[:,0]), np.max(n[:,0]), "Steady-state carrier density range", color='k')
            pulse_1_wavelength_annotation = wavelength_annotation(sim_params.pulse_1_wavelength,"Pulse 1 wavelength", color='darkorange',)
            pulse_2_wavelength_annotation = wavelength_annotation(sim_params.pulse_2_wavelength,"Pulse 2 wavelength", color='lime',)
            wavelengths_annotation = (pulse_1_wavelength_annotation, pulse_2_wavelength_annotation)

            plot_modal_gain_minus_alpha(
                n_min=np.min(n),
                n_max=np.max(n),
                wavelength_min=sim_params.spectrum_wavelength_min,
                wavelength_max=sim_params.spectrum_wavelength_max,
                modal_gain=soa_material.modal_gain,
                alpha = soa_material.alpha,
                title="gm(n,λ)-α",
                wavelengths_annotation=wavelengths_annotation,
                n_spans_annotation=n_ss_annotation,
                outfile=case_processed_save_dir / f"{soa_name}_modal_gain_minus_alpha.{img_ext}",
            )

            plot_modal_gain_minus_alpha(
                n_min=np.min(n),
                n_max=np.max(n),
                wavelength_min=spectrum.min,
                wavelength_max=spectrum.max,
                modal_gain=soa_material.modal_gain,
                alpha = 0,
                title="gm(n,λ)",
                wavelengths_annotation=wavelengths_annotation,
                n_spans_annotation=n_ss_annotation,
                outfile=case_processed_save_dir / f"{soa_name}_modal_gain.{img_ext}",
            )

        if VERBOSE:
            stop_b = time.perf_counter()
            print(f"{case} block B execution time: {stop_b - start_b} s.")


    if VERBOSE:
        print(f"\n\n********* PROCESSING END *********\n\n")


def main():

    parser = ArgumentParser()
    add_args_to_parser(parser,TwoSoasSweepSoaSimulationParams, "./sim_configs/examples/two_soas_sweep__example.toml")
    args = parser.parse_args()

    exp_setup = ExperimentSetup.from_args(args, TwoSoasSweepSoaSimulationParams)

    if exp_setup.sim_data_dir:
        exp_setup.update_from_dir(TwoSoasSweepSoaSimulationParams)
        results = load_simulation_results_from_dir_with_subruns_multiple_soas(exp_setup.sim_data_dir)
    else:
        results = simulate(exp_setup)

    if exp_setup.process:
        process(exp_setup=exp_setup, results=results)


if __name__ == '__main__':
    main()