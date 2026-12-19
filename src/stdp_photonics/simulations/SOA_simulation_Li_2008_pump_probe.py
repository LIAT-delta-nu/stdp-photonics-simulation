VERBOSE = True
OUTDIR = "./out"


import numpy as np
import csv
from dataclasses import dataclass
from argparse import ArgumentParser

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
from stdp_photonics.plots import (
    plot_carrier_density, 
    plot_probe_gain_dB, 
    plot_signal_output, 
    plot_modal_gain_minus_alpha,
    wavelength_annotation,
    n_span_annotation,
)
from stdp_photonics.experiment_setup import ExperimentSetup, add_args_to_parser, load_simulation_results_from_dir
from stdp_photonics.results_manager import save_configs, save_soa_sim_result, create_processed_dir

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
# ... (see PumpProbeSoaSimulationParams dataclass for the values of this section)


@cli_config
@toml_config(section="soa_sim_params")
@dataclass
class PumpProbeSoaSimulationParams(SoaSimulationParams):
    sim_type_name : str = "pump_probe"

    # Pump pulse
    pump_pulse_wavelength: float = 1551e-9
    pump_pulse_power_peak: float = 5e-3
    pump_pulse_width: float = 65e-12
    pump_pulse_t_peak: float = 200e-12
    pump_pulse_forward: bool = True

    # Pump CW
    pump_cw_wavelength: float = 1560e-9
    pump_cw_power: float = 5e-3
    pump_cw_forward: bool = True

    # Probe
    probe_wavelength: float = 1580e-9
    probe_power: float = 40e-9
    probe_forward: bool = True


    @property
    def input_signals_forward_list(self):
        # Input signals
        signals_forward = []
        
        ## Pump pulse
        if self.pump_pulse_forward:
            pump_pulse_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
                signal_power=lambda t : signals.gaussian_pulse(
                    t,
                    power_peak=self.pump_pulse_power_peak,
                    pulse_width=self.pump_pulse_width,
                    t_peak=self.pump_pulse_t_peak,
                ),
                spectral_position=self.pump_pulse_wavelength
            )
            signals_forward.append(pump_pulse_signal)

        ## Pump CW
        if self.pump_cw_forward:
            pump_cw_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
                signal_power=lambda _ : self.pump_cw_power,
                spectral_position=self.pump_cw_wavelength
            )
            signals_forward.append(pump_cw_signal)

        return signals_forward


    @property
    def input_signals_backward_list(self):
        # Input signals
        signals_backwards = []
        
        ## Pump pulse
        if not self.pump_pulse_forward:
            pump_pulse_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
                signal_power=lambda t : signals.gaussian_pulse(
                    t,
                    power_peak=self.pump_pulse_power_peak,
                    pulse_width=self.pump_pulse_width,
                    t_peak=self.pump_pulse_t_peak,
                ),
                spectral_position=self.pump_pulse_wavelength
            )
            signals_backwards.append(pump_pulse_signal)

        ## Pump CW
        if not self.pump_cw_forward:
            pump_cw_signal = self.spectrum.monochromatic_signal_to_full_spectrum(
                signal_power=lambda _ : self.pump_cw_power,
                spectral_position=self.pump_cw_wavelength
            )
            signals_backwards.append(pump_cw_signal)

        return signals_backwards


def simulate(exp_setup : ExperimentSetup):
    
    results : dict[str, dict[str, SoaSimulationResult]] = {}

    save_dir = exp_setup.outdir / exp_setup.full_run_name 
    for case in exp_setup.cases:
        if VERBOSE:
            print(case)

        # First, simulate SOA with no propagation to find the initial condition of the main simulation
        # Second, do the main simulation using use the steady state of the previous simulation 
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
        sim_params_initial_condition.pump_pulse_power_peak = 0.0
        # sim_params_initial_condition.pump_cw_power = 0.0
        sim_params_initial_condition.probe_power = 0.0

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
        
        # Use steady state n(z) (without pump nor probe) as initial condition for main simulation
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

        #########################################
        # Processing simulation results         #
        #########################################

        result = results[case]
        n = result.n
        t_eval = result.t
        z = result.z
        power_forward_by_wavelength = result.P_forward      #[t, z, wavelength]
        power_backward_by_wavelength = result.P_backward    #[t, z, wavelength]

        soa_material = exp_setup.soa_material[case]
        soa_dims = exp_setup.soa_dims[case]
        sim_params = exp_setup.sim_params[case]
        spectrum : DiscreteSpectrum = sim_params.spectrum

        # Probe
        probe_power = sim_params.probe_power
        probe_wavelength = sim_params.probe_wavelength
        probe_spectrum_idx = spectrum.get_index(probe_wavelength)
        probe_output_spatial_idx = -1 if sim_params.probe_forward else 0

        probe_input_power_by_wavelength = spectrum.monochromatic_signal_to_full_spectrum(lambda _: probe_power, probe_wavelength)(t=0)

        probe_input_power = np.full_like(t_eval, probe_power)
        probe_output_power = np.array([
            # probe_output_power indexing: [t]
            # soa_propagate_power return value indexing: [z, wavelength]
            soa_propagate_power(
                probe_input_power_by_wavelength, 
                spectrum,
                n,
                z,
                soa_material,
                soa_dims,
                forward=sim_params.probe_forward,
            )[probe_output_spatial_idx][probe_spectrum_idx]
            for n in n.T
        ])

        ase_power_at_probe_wavelength = power_backward_by_wavelength[:, probe_output_spatial_idx, probe_spectrum_idx]

        probe_output_power_minus_ase = probe_output_power - ase_power_at_probe_wavelength

        ## Probe gain
        probe_gain_dB = np.array([10*np.log10(p_out/probe_power) for p_out in probe_output_power_minus_ase])

        # Pump pulse
        pump_pulse_input_spatial_idx = 0 if sim_params.pump_pulse_forward else -1
        pump_pulse_output_spatial_idx = -1 if sim_params.pump_pulse_forward else 0
        pump_pulse_spectrum_idx = spectrum.get_index(sim_params.pump_pulse_wavelength)

        pump_pulse_input_power = power_forward_by_wavelength[:, pump_pulse_input_spatial_idx, pump_pulse_spectrum_idx]
        pump_pulse_output_power = power_forward_by_wavelength[:, pump_pulse_output_spatial_idx, pump_pulse_spectrum_idx]

        pump_pulse_input_measurements = signals.measure_pulse(pump_pulse_input_power, t_eval)
        pump_pulse_output_measurements = signals.measure_pulse(pump_pulse_output_power, t_eval)

        save_dir = create_processed_dir(exp_setup.outdir / exp_setup.full_run_name / case)
        save_dir.mkdir(parents=True, exist_ok=True)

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
                pump_input_power_W=pump_pulse_input_power,
                pump_output_power_W=pump_pulse_output_power,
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
                    pump_pulse_input_power,
                    pump_pulse_output_power,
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

        pump_pulse_input_measurements["name"] = "input"
        pump_pulse_output_measurements["name"] = "output"

        pump_pulse_measurements = [
            pump_pulse_input_measurements,
            pump_pulse_output_measurements,
        ]

        with open(save_dir / "pump_pulse_info.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=pump_pulse_measurements[0].keys())
            writer.writeheader()
            writer.writerows(pump_pulse_measurements)

        # ============================================================
        # Create and save plots
        # ============================================================
        ### Modal gain - losses ###
        n_ss_annotation = n_span_annotation(np.min(n[:,0]), np.max(n[:,0]), "Steady-state carrier density range", color='k')
        pump_pulse_wavelength_annotation = wavelength_annotation(sim_params.pump_pulse_wavelength,"Pump pulse", color='darkorange',)
        pump_cw_wavelength_annotation = wavelength_annotation(sim_params.pump_cw_wavelength,"Pump CW", color='lime',)
        probe_wavelength_annotation = wavelength_annotation(sim_params.probe_wavelength,"Probe", color='blueviolet',)
        wavelengths_annotation = (pump_pulse_wavelength_annotation, pump_cw_wavelength_annotation, probe_wavelength_annotation)
        plot_modal_gain_minus_alpha(
            n_min=np.min(n),
            n_max=np.max(n),
            wavelength_min=spectrum.min,
            wavelength_max=spectrum.max,
            modal_gain=soa_material.modal_gain,
            alpha = soa_material.alpha,
            wavelengths_annotation=wavelengths_annotation,
            n_spans_annotation=n_ss_annotation,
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
            wavelengths_annotation=wavelengths_annotation,
            n_spans_annotation=n_ss_annotation,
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
            signal_power_input=pump_pulse_input_power,
            signal_power_output=pump_pulse_output_power,
            show=False,
            outfile=save_dir / "probe_gain_dB.svg",
        )

        ### Pump input and output ###
        _, ax = plot_signal_output(
            t_eval,
            pump_pulse_input_power,
            label="Input",
            # outfile=save_dir / "pump_pulse_input_output.svg",
            show=False,
        )

        plot_signal_output(
            t_eval,
            pump_pulse_output_power,
            ax=ax,
            label="Output",
            title="Pump signal",
            outfile=save_dir / "pump_pulse_input_output.svg",
            show=False,
        )

        ### Pump input and output (normalized) ###
        _, ax = plot_signal_output(
            t_eval,
            pump_pulse_input_power/max(pump_pulse_input_power),
            label="Input",
            title="Pump signal",
            # outfile=save_dir / "pump_pulse_input_output.svg",
            show=False,
        )
        plot_signal_output(
            t_eval,
            pump_pulse_output_power/max(pump_pulse_output_power),
            ax=ax,
            label="Output",
            ylabel="Normalized power [a.u.]",
            outfile=save_dir / "pump_pulse_input_output_normalized.svg",
            show=False,
        )


def main():

    parser = ArgumentParser()
    add_args_to_parser(parser, PumpProbeSoaSimulationParams, "./sim_configs/examples/pump_probe__example.toml")

    args = parser.parse_args()

    exp_setup = ExperimentSetup.from_args(args, PumpProbeSoaSimulationParams)

    if exp_setup.sim_data_dir:
        results = load_simulation_results_from_dir(exp_setup.sim_data_dir)
        exp_setup.update_from_dir(PumpProbeSoaSimulationParams)
    else:
        results = simulate(exp_setup)

    if exp_setup.process:
        process(exp_setup=exp_setup, results=results)



if __name__ == '__main__':
    main()