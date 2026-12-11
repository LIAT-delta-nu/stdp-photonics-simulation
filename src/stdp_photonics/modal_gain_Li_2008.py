N_CENTER_DEFAULT = 5.1e+24
N_SWEEP_WIDTH_DECADES_DEFAULT = 1
N_SWEEP_N_DEFAULT = 50
LAMBDA_CENTER_DEFAULT = 1.55e-6
LAMBDA_SWEEP_WIDTH_DEFAULT = 0.1e-6
LAMBDA_SWEEP_N_DEFAULT = 50

OUTDIR_DEFAULT = "./out/"
CONFIG_FILE_DEFAULT = "./sim_configs/examples/pump_probe__example.toml"

SIM_TYPE_NAME = 'modal_gain_map'

import numpy as np
from stdp_photonics.devices.SOA_model_Li_2008 import SoaMaterial
from stdp_photonics.plots import plot_modal_gain_minus_alpha_mesh
from stdp_photonics.config import cli_config
from stdp_photonics.config.toml_config import load_toml_config_as_dict
from dataclasses import dataclass, asdict
from argparse import ArgumentParser
from pathlib import Path
import copy
from datetime import datetime


@cli_config
@dataclass
class ModalGainPlotParams():
    n_center : float = N_CENTER_DEFAULT
    n_sweep_width_decades : float = N_SWEEP_WIDTH_DECADES_DEFAULT
    n_sweep_n : int = N_SWEEP_N_DEFAULT
    lambda_center : float = LAMBDA_CENTER_DEFAULT
    lambda_sweep_width : float = LAMBDA_SWEEP_WIDTH_DEFAULT
    lambda_sweep_n : int = LAMBDA_SWEEP_N_DEFAULT


@dataclass
class ModalGainPlotSetup():
    full_run_name: str
    # timestamp: str
    
    cases: list[str]
    default_case: str

    params: ModalGainPlotParams
    soa_material: dict[str, SoaMaterial]

    log : bool

    outdir: Path

    @classmethod
    def from_args(
        cls,
        args,
        timestamp=None,
    ) -> ModalGainPlotSetup:

        outdir = Path(args.outdir)
        config_file = args.config_file
        run_name = args.run_name
        params = ModalGainPlotParams().update_from_cli_args(args)
        log = args.log

        cases = list(dict.fromkeys(args.cases or load_toml_config_as_dict(config_file)))
        if not cases:
            raise ValueError("No simulation cases specified.") 
        
        default_case = args.default_case or cases[0]
        default_soa_material = SoaMaterial.from_toml(
            config_file, f"{default_case}.soa_material"
        )

        # Load all cases:
        # 1. Load default values
        # 2. Override with any case-specific modification
        # 3. Override with any cli parameter
        soa_material = {}
        for case in cases:
            soa_material[case] = copy.copy(
                default_soa_material
            )
            soa_material[case].update_from_toml(
                config_file, f"{case}.soa_material"
            ).update_from_cli_args(args)

        soa_material["default"] = soa_material[default_case]

        if not timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if run_name:
            full_run_name = f"{timestamp}__{SIM_TYPE_NAME}__{run_name}"
        else:
            full_run_name = f"{timestamp}__{SIM_TYPE_NAME}"

        return cls(
            full_run_name=full_run_name,
            # timestamp=timestamp,
            cases=cases,
            default_case=default_case,
            params=params,
            soa_material=soa_material,
            log=log,
            outdir=outdir,
        )


def add_args_to_parser(
    parser:ArgumentParser, 
    default_config_file: Path | str,
) -> ArgumentParser:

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
        default=OUTDIR_DEFAULT,
    )

    parser.add_argument(
        "--run-name",
        type=str,
    )

    parser.add_argument(
        "--log",
        action="store_true",
        help="Use logarithmic color normalization",
    )

    sim_params_arg_group = parser.add_argument_group("Simulation parameters")
    soa_configs_arg_group = parser.add_argument_group("SOA configurations", "Arguments to configure the SOA characteristics and working conditions (these args override the config files values).")
    
    soa_configs_arg_group.add_argument("--config-file", type=Path, default=default_config_file)
    SoaMaterial.add_cli_args_to_parser(soa_configs_arg_group)
    ModalGainPlotParams.add_cli_args_to_parser(sim_params_arg_group)

    return parser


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

    parser = ArgumentParser()
    default_config_file = CONFIG_FILE_DEFAULT
    args = add_args_to_parser(parser, default_config_file).parse_args()
    sim_setup = ModalGainPlotSetup.from_args(args=args)

    for case in sim_setup.cases:
        print(case)
        
        save_dir = sim_setup.outdir / sim_setup.full_run_name / case
        save_dir.mkdir(parents=True, exist_ok=True)
        material = sim_setup.soa_material[case]
        N, Lambdas = modal_gain_mesh(**asdict(sim_setup.params))
        M = material.modal_gain(N, Lambdas)

        plot_modal_gain_minus_alpha_mesh(
            N, 
            Lambdas, 
            M - material.alpha,
            title="gm(n,λ)-α",
            log=sim_setup.log,
            outfile=save_dir / "modal_gain_minus_alpha.svg"
        )

        plot_modal_gain_minus_alpha_mesh(
            N, 
            Lambdas, 
            M,
            title="gm(n,λ)",
            log=sim_setup.log,
            outfile=save_dir / "modal_gain.svg"
        )


if __name__ == '__main__':
    main()