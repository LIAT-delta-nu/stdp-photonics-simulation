N_CENTER_DEFAULT = 5.1e+24
N_SWEEP_WIDTH_DECADES = 1
LAMBDA_CENTER_DEFAULT = 1.55e-6
LAMBDA_SWEEP_WIDTH_DEFAULT = 0.1e-6

import numpy as np
import matplotlib.pyplot as plt
from stdp_photonics.devices.SOA_model_Li_2008 import SoaMaterial
from stdp_photonics.plots import plot_modal_gain_minus_alpha_mesh, plot_modal_gain_minus_alpha_sign_mesh
from stdp_photonics.config import toml_config, cli_config
from dataclasses import dataclass
from argparse import ArgumentParser
from pathlib import Path

@cli_config
@toml_config(section="soa_material")
@dataclass
class ModalGainPlotParams():
    n_center : float = N_CENTER_DEFAULT
    n_sweep_width_decades : float = N_SWEEP_WIDTH_DECADES
    lambda_center : float = LAMBDA_CENTER_DEFAULT
    lambda_sweep_width : float = LAMBDA_SWEEP_WIDTH_DEFAULT

def add_args_to_parser(
    parser:ArgumentParser, 
    default_config_file: Path | str,
):

    parser.add_argument(
        "--cases",
        type=str,
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--default-case",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
    )

    sim_params_arg_group = parser.add_argument_group("Simulation parameters")
    soa_configs_arg_group = parser.add_argument_group("SOA configurations", "Arguments to configure the SOA characteristics and working conditions (these args override the config files values).")
    
    soa_configs_arg_group.add_argument("--soa-material-file", type=Path, default=None)
    SoaMaterial.add_cli_args_to_parser(soa_configs_arg_group)
    ModalGainPlotParams.add_cli_args_to_parser(sim_params_arg_group)



DEFAULT_CASE = "case_a"
CASES = (
    "case_a", 
    # "case_b", 
    # "case_c", 
    # "case_d",
)

def modal_gain_mesh(
        n_center: float,
        lambda_center: float,
        lambda_sweep_width: float = 50e-9,
        n_sweep_width_decades: int = 4,
        lambda_sweep_n : int = 100,
        n_sweep_n : int = 100,
):
    log10_n = np.log10(n_center)
    ns = np.logspace(log10_n - n_sweep_width_decades / 2, log10_n + n_sweep_width_decades / 2, lambda_sweep_n)
    lambdas = np.linspace(lambda_center - lambda_sweep_width / 2, lambda_center + lambda_sweep_width / 2, n_sweep_n)

    N, Lambdas = np.meshgrid(ns, lambdas)

    return N, Lambdas



def main():

    material = SoaMaterial.from_toml("sim_configs/SOA_simulation_Li_2008.toml",f"{DEFAULT_CASE}.soa_material")

    for case in CASES:
        print(case)

        material.update_from_toml("sim_configs/SOA_simulation_Li_2008.toml",f"{case}.soa_material")

        N, Lambdas = modal_gain_mesh(
            n_center=5.1e+24,
            n_sweep_width_decades=1,
            lambda_center=1.55e-6,
            lambda_sweep_width=0.1e-6
        )

        M = material.modal_gain(N, Lambdas) - material.alpha

        plot_modal_gain_minus_alpha_mesh(N, Lambdas, M)


    plt.show()


if __name__ == '__main__':
    main()