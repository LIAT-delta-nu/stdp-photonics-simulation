
from argparse import ArgumentParser
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
import copy
import re
from collections.abc import Sequence

from stdp_photonics.devices import (
    SoaConditions,
    SoaMaterial,
    SoaDimensions,
    SoaSimulationParams,
    SoaSimulationResult,
)

from stdp_photonics.results_manager import load_soa_sim_result
from stdp_photonics.config.toml_config import load_toml_config_as_dict

DEFAULT_OUTDIR = "./out"

@dataclass
class ExperimentSetup:

    full_run_name: str
    timestamp: str
    sim_type_name: str

    cases: list[str]
    default_case: str

    soa_conditions: dict[str, SoaConditions | dict[str, SoaConditions]]
    soa_material: dict[str, SoaMaterial]
    soa_dims: dict[str, SoaDimensions]
    sim_params: dict[str, SoaSimulationParams]

    sim_data_dir : Path | str | None
    outdir : Path | str | None
    process : bool
    fast : bool
    img_out_type : str
    img_out_raster : bool

    @classmethod
    def from_args(
        cls,
        args,
        sim_params_class: type[SoaSimulationParams],
        # soa_names: tuple[str] | None = None,
        timestamp: str | None = None,
    ) -> ExperimentSetup:
        """
        args: cmdline args as returned by ArgumentParser.parse_args()
        sim_params_class: Class which contains the simulation parameters. 
            It is specific to each simulation type (PumpProbe, TwoPulses, etc.).
            It must be a child of SoaSimulationParams.
        # soa_names: Names of all the SOAs for which to load SoaConditions.
        #     Currently only used for TwoSoas type simulation (not used for PumpProbe, TwoPulses, or TwoPulsesSweep)
        #     If present, ExperimentSetup.soa_conditions[case] is a dictionary where each key is a soa name and the value is the SoaConditions object
        #     If not present, ExperimentSetup.soa_conditions[case] is a SoaConditions object
        """
        sim_data_dir = args.sim_data_dir
        process = not args.no_processing
        outdir = args.outdir
        fast = args.fast

        # output directory is defined by the following configs:
        # - 1. sim_data_dir parent directory, if sim_data_dir is passed as cli argument (highest priority)
        # - 2. outdir cli argument 
        # - 3. Directory specified in DEFAULT_OUTDIR variable

        if outdir is None:
            outdir = Path(DEFAULT_OUTDIR)

        if sim_data_dir:
            sim_data_dir = Path(sim_data_dir)
            outdir = sim_data_dir.parent

        if outdir:
            outdir = Path(outdir)

        # Configuration files
        config_file = args.config_file

        soa_conditions_file = args.soa_conditions_file or config_file
        soa_material_file = args.soa_material_file or config_file
        soa_dims_file = args.soa_dims_file or config_file
        sim_params_file = args.sim_params_file or config_file

        soa_conditions = {}
        soa_material = {}
        soa_dims = {}
        sim_params = {}

        # Cases
        cases = list(dict.fromkeys(args.cases or load_toml_config_as_dict(sim_params_file)))

        if not cases:
            raise ValueError("No simulation cases specified.") 

        default_case = args.default_case or cases[0]

        default_soa_material = SoaMaterial.from_toml(soa_material_file, case=default_case)

        default_soa_dims = SoaDimensions.from_toml(soa_dims_file, case=default_case)

        default_sim_params = sim_params_class.from_toml(sim_params_file, case=default_case)

        if hasattr(sim_params_class,"soa_names") and hasattr(args, "soa_names"):
            default_sim_params.soa_names = args.soa_names
        
        if hasattr(sim_params_class,"soa_names"):
            default_soa_conditions = {
                soa_name: SoaConditions.from_toml(
                    soa_conditions_file, 
                    case=default_case,
                    section=f"{SoaConditions._toml_section}.{soa_name}"
                ) for soa_name in default_sim_params.soa_names
            }
        else: 
            default_soa_conditions = SoaConditions.from_toml(soa_conditions_file, case=default_case)

        # Load all cases:
        # 1. Load default values
        # 2. Override with any case-specific modification
        # 3. Override with any cli parameter
        for case in cases:
            soa_conditions[case] = copy.copy(default_soa_conditions)
            if hasattr(sim_params_class,"soa_names"):
                for soa_name in default_sim_params.soa_names:
                    soa_conditions[case][soa_name].update_from_toml(
                        soa_conditions_file,
                        case=case,
                        section=f"{SoaConditions._toml_section}.{soa_name}"
                    ).update_from_cli_args(args)
            else: 
                soa_conditions[case].update_from_toml(soa_conditions_file, case=case).update_from_cli_args(args)

            soa_material[case] = copy.copy(default_soa_material)
            soa_material[case].update_from_toml(soa_material_file, case=case).update_from_cli_args(args)

            soa_dims[case] = copy.copy(default_soa_dims)
            soa_dims[case].update_from_toml(soa_dims_file, case=case).update_from_cli_args(args)

            sim_params[case] = copy.copy(default_sim_params)
            sim_params[case].update_from_toml(sim_params_file, case=case).update_from_cli_args(args)

        soa_conditions["default"] = soa_conditions[default_case]
        soa_material["default"] = soa_material[default_case]
        soa_dims["default"] = soa_dims[default_case]
        sim_params["default"] = sim_params[default_case]

        if fast:
            img_out_type = 'pdf'
            img_out_raster = True
            for sim_param in sim_params.values():
                sim_param.Nz = 11
        else:
            img_out_type = 'svg'
            img_out_raster = False

        # Timestamp
        if not timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Full run name
        sim_type_name=sim_params["default"].sim_type_name
        run_name = sim_params["default"].run_name
        
        if sim_data_dir:
            full_run_name = Path(sim_data_dir).name
        elif run_name:
            full_run_name = f"{timestamp}__{sim_type_name}__{run_name}"
        else:
            full_run_name = f"{timestamp}__{sim_type_name}"

        return cls(
            full_run_name=full_run_name,
            timestamp=timestamp,
            sim_type_name=sim_type_name,
            sim_data_dir=sim_data_dir,
            outdir=outdir,
            process=process,
            fast=fast,
            img_out_type=img_out_type,
            img_out_raster=img_out_raster,
            cases=cases,
            default_case=default_case,
            soa_conditions=soa_conditions,
            soa_material=soa_material,
            soa_dims=soa_dims,
            sim_params=sim_params,
        )

    def update_from_dir(
        self, 
        sim_params_class: type[SoaSimulationParams],
        filename : str = 'config.toml',
    ):
        load_sim_and_soa_configs_from_dir(
            self.sim_data_dir, 
            sim_params_class,
            self.sim_params,
            self.soa_conditions,
            self.soa_material,
            self.soa_dims,
            filename,
        )

def load_sim_and_soa_configs_from_dir(
    outdir: Path,
    sim_params_class: type[SoaSimulationParams],
    sim_params : dict[str, SoaSimulationParams],
    soa_conditions : dict[str, SoaConditions],
    soa_material : dict[str, SoaMaterial],
    soa_dims : dict[str, SoaDimensions],
    filename : str = 'config.toml',
):

    for case_dir in sorted(outdir.iterdir()):

        data_file = case_dir / filename

        if not case_dir.is_dir() or not data_file.is_file():
            continue

        case = case_dir.name

        sim_params[case] = sim_params_class.from_toml(data_file, case=case)
        soa_material[case] = SoaMaterial.from_toml(data_file, case=case)
        soa_dims[case] = SoaDimensions.from_toml(data_file, case=case)

        if hasattr(sim_params[case], "soa_names"):
            soa_conditions[case] = {}
            for soa_name in sim_params[case].soa_names:
                soa_conditions[case][soa_name] = SoaConditions.from_toml(data_file, case=case, section=f"{SoaConditions._toml_section}.{soa_name}")
        else:
            soa_conditions[case] = SoaConditions.from_toml(data_file, case=case)


def load_simulation_results_from_dir(
    outdir: Path,
    filename : str = 'soa_sim_results.npz',
) -> dict[str, dict[str, SoaSimulationResult]]:

    results = {}
    for case_dir in sorted(outdir.iterdir()):

        data_file = case_dir / filename

        if not case_dir.is_dir() or not data_file.is_file():
            continue

        results[case_dir.name] = load_soa_sim_result(case_dir, filename=filename)

    return results


def load_simulation_results_from_dir_with_subruns(
    outdir: Path,
    filename : str = 'soa_sim_results.npz',
) -> dict[str, dict[str, SoaSimulationResult]]:

    results = {}

    for case_dir in sorted(outdir.iterdir()):

        if not case_dir.is_dir():
            continue

        case_results = {}
        for run_dir in sorted(case_dir.iterdir()):

            data_file = run_dir / filename
            if not run_dir.is_dir() or not data_file.is_file():
                continue

            case_results[run_dir.name] = load_soa_sim_result(run_dir, filename=filename)

        if case_results:
            results[case_dir.name] = case_results

    return results


def load_simulation_results_from_dir_with_subruns_multiple_soas(
    outdir: Path,
    base_filename : str = 'soa_sim_results',
    extension : str = 'npz',
) -> dict[str, dict[str, dict[str, SoaSimulationResult]]]:

    regex_pattern = re.compile(rf"(.*)_{re.escape(base_filename)}\.{re.escape(extension.lstrip('.'))}")

    results = {}

    for case_dir in sorted(outdir.iterdir()):

        if not case_dir.is_dir():
            continue

        case_results = {}
        for run_dir in sorted(case_dir.iterdir()):
            if not run_dir.is_dir():
                continue

            run_results = {}
            run_results = {
                match.group(1): load_soa_sim_result(run_dir, filename=filename.name)
                for filename in sorted(run_dir.iterdir())
                if filename.is_file() and (match := regex_pattern.fullmatch(filename.name))
            }

            if run_results:
                case_results[run_dir.name] = run_results

        if case_results:
            results[case_dir.name] = case_results

    return results


def add_args_to_parser(
    parser:ArgumentParser, 
    sim_params_class: type[SoaSimulationParams],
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

    soa_configs_arg_group = parser.add_argument_group("SOA configurations", "Arguments to configure the SOA characteristics and working conditions (these args override the config files values).")
    sim_params_arg_group = parser.add_argument_group("Simulation configurations", "Arguments to control the simulation, such as spatial and spectral discretization, number of pulses in sweep, pulse wavelengths, and more (these args override the config files values).")
    config_files_arg_group = parser.add_argument_group("Config files")

    config_files_arg_group.add_argument("--config-file", type=Path, default=Path(default_config_file))
    config_files_arg_group.add_argument("--soa-conditions-file", type=Path, default=None)
    config_files_arg_group.add_argument("--soa-material-file", type=Path, default=None)
    config_files_arg_group.add_argument("--soa-dims-file", type=Path, default=None)
    config_files_arg_group.add_argument("--sim-params-file", type=Path, default=None)

    for c in [SoaMaterial, SoaDimensions, SoaConditions]:
        c.add_cli_args_to_parser(soa_configs_arg_group)

    sim_params_class.add_cli_args_to_parser(sim_params_arg_group)

    parser.add_argument(
        "--sim-data-dir",
        type=Path,
        default=None,
        help="Directory containing previously generated simulation data. "
             "If present, simulation is skipped and the data stored in this dir is processed.",
    )

    parser.add_argument(
        "--no-processing",
        action='store_true',
        help="If present, the processing of the simulation data is ommitted.",
    )

    parser.add_argument(
        "--fast",
        action='store_true',
        help="If present, simulation uses lower spatial resolution and processing outputs figures with lower quality to speed up execution.",
    )

