# Photonic STDP simulation

_NOTE: The simulation scripts, written in Python, should be cross-platform, but are only tested on Windows 10._

_NOTE: All simulations scripts where developed and tested using Python 3.15. They may or may not work as intended using other Python versions._

Simulation of time difference detection and weight update calculation for neural networks implemented in photonic hardware.

## Installation

It is not necessary but strongly recommended to install the project in a virtual environment.

To create a virtual environment, run:
```
.\create_venv.ps1
```

To activate the virtual environment, run:
```
.\activate_venv.ps1
```

To install the project and all of its dependencies, run:
```
.\install_project.ps1
```

To deactivate the virtual environment, run:
```
.\deactivate_venv.ps1
```

## Dependencies

All python dependencies are listed in the `requirements.txt` file.


## Usage

The main simulations available are:
 - **pump-probe**: Propagation of a pump (strong pulse) and probe (weak constant). The probe is used to measure the gain in the SOA caused by the pump.
 - **two-pulses**: Propagation of two pulses, to simulate the effect of the first pulse in the second pulse output. 
 - **two-pulses-sweep**: Multiple propagations of two pulses with varying time difference between them. 

Installing the package provides command-line tools which can be run directly to execute the simulations (no need to call python manually from the command-line):


```
pump-probe [OPTIONS]
```

```
two-pulses [OPTIONS]
```

```
two-pulses-sweep [OPTIONS]
```

_Note: if the project was installed in a virtual environment, the virtual environment needs to be active for these command-line tools to be available_

### pump-probe

_TODO: complete this section_
 
### two-pulses

_TODO: complete this section_

### two-pulses-sweep

This scripts simulates multiple sweeps of of two pulses propagating through the SOA, where each iteration of each sweep increases the time bewteen the two pulses.

The simulations in the script are organized as follows:
 - There are 1 or more cases. Each case can have its own SOA and simulation configurations.
 - Each case performs a sweep simulations of 2 propagationg pulses with the same SOA and simulation configurations but with different temporal separation between pulses. The sweeps may consist of 1 or more iterations.

To execute the simulation, run:

```
two-pulses-sweep [OPTIONS]
```

Many parameters of the SOA and the simulation itself can be controlled through a config file or through CLI arguments. 

To display a help message with all arguments available:

```
two-pulses-sweep -h
```

The simulation can read configurations from a config file in toml format:

```
two-pulses-sweep --config-file <path to config file>
```

An example config file is located in `.\sim_configs\SOA_simulation_Li_2008_two_pulses_sweep_example.toml`. For example, to execute the simulation with this configuration file, run:

```
two-pulses-sweep --config-file sim_configs\SOA_simulation_Li_2008_two_pulses_sweep_example.toml
```

Configurations can also be specified through command-line arguments. The configuration values passed by command-line arguments override the ones specified in the config file. For example, the following command runs the simulation with all the configurations of the example config file, except Nz, where the value 1001 is used instead of the one in the config file:

```
two-pulses-sweep --config-file sim_configs\SOA_simulation_Li_2008_two_pulses_sweep_example.toml --Nz 1001
```