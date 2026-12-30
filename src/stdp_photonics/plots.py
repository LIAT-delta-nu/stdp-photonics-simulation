import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm, SymLogNorm, to_rgba
import matplotlib.colors as mc
import numpy as np
from pathlib import Path
from collections.abc import Callable, Sequence
import colorsys
from functools import wraps
from dataclasses import dataclass

# ============================================================
# Helper functions
# ============================================================
# Source - https://stackoverflow.com/a/49601444
# Posted by Ian Hincks, modified by community. See post 'Timeline' for change history
# Retrieved 2026-11-11, License - CC BY-SA 4.0

def lighten_color(color, amount=0.5):
    """
    Lightens the given color by multiplying (1-luminosity) by the given amount.
    Input can be matplotlib color string, hex string, or RGB tuple.

    Examples:
    >> lighten_color('g', 0.3)
    >> lighten_color('#F034A3', 0.6)
    >> lighten_color((.3,.55,.1), 0.5)
    """
    # import matplotlib.colors as mc
    # import colorsys
    try:
        c = mc.cnames[color]
    except:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])

# TODO: add the decorator to all plot functions
def standard_x_vs_y_plot(
    default_title : str = None, 
    default_x_label : str = None, 
    default_y_label : str = None
):
    def decorator(func):
        @wraps(func)
        def wrapper(
            *args,
            title : str = default_title,
            show : bool=False,
            outfile: str | Path = None,
            grid : bool = True,
            grid_minor : bool = True,
            xlabel : str = default_x_label,
            ylabel : str = default_y_label,
            ax: Axes = None,
            figsize: tuple = (4.0, 4.0),
            **kwargs
        ):
            if ax is None:
                fig, ax = plt.subplots(figsize=figsize)
            else:
                fig = ax.figure

            fig.set_tight_layout(True)

            func(*args, ax=ax, **kwargs)

            if xlabel is not None:
                ax.set_xlabel(xlabel)
            if ylabel is not None:
                ax.set_ylabel(ylabel)
            if title:
                ax.set_title(title)

            ax.tick_params(which="major", length=6, width=1)
            ax.tick_params(which="minor", length=3, width=0.7)

            if grid_minor:
                ax.minorticks_on()
                ax.grid(True, "both", alpha=0.3)
            if grid:
                ax.grid(True, "major", alpha=1.0)
            if show:
                fig.show()
            if outfile is not None:
                fig.savefig(outfile)
                plt.close(fig)

            return fig, ax

        return wrapper
    return decorator


# ============================================================
# Plot carrier density
# ============================================================
def plot_carrier_density(
    t,
    z,
    n,
    outfile: str | Path = None, 
    ax: Axes = None,
    show: bool = False,
    figsize: tuple = (6, 4.0),
):
    if ax:
        fig = ax.figure
    else:
        fig, ax = plt.subplots(figsize=figsize)
    
    fig.set_tight_layout(True)

    pcm = ax.pcolormesh(
        t*1e12, z*1e6, n,
        norm="log",
        shading="auto",
        # vmin=1e22,
        # vmax=1e26,
    )
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Position z (um)")
    fig.colorbar(pcm, ax=ax, label="Carrier density (m$^{-3}$)")
    ax.set_title("SOA carrier-density dynamics")

    if outfile:
        fig.savefig(outfile)
        plt.close(fig)

    if show:
        fig.show()
    else:
        pass

    return fig, ax

# ============================================================
# Plot signal output
# ============================================================

def plot_signal_output(
    t,
    signal_output,
    label=None,
    ylabel: str = 'Power [W]',
    xlabel: str = 'Time [ps]',
    color=None,
    linestyle='-',
    grid : bool = True,
    grid_minor : bool = True,
    title : str = "SOA output",
    outfile: str | Path = None,
    ax: Axes = None,
    show: bool = False,
    figsize: tuple = (6, 4.0),
    rasterized=False,
):
    if ax:
        fig = ax.figure
    else:
        fig, ax = plt.subplots(figsize=figsize)

    fig.set_tight_layout(True)

    ax.plot(
        t * 1e12,
        signal_output,
        label=label,
        color=color,
        linestyle=linestyle,
        rasterized=rasterized,
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.tick_params(which="major", length=6, width=1)
    ax.tick_params(which="minor", length=3, width=0.7)

    if grid_minor:
        ax.minorticks_on()
        ax.grid(True, "both", alpha=0.3)
    if grid:
        ax.grid(True, "major", alpha=1.0)
    if label:
        ax.legend()
    if show:
        fig.show()
    if outfile:
        fig.savefig(outfile)
        plt.close(fig)
    else:
        pass

    return fig, ax

# ============================================================
# Plot probe gain
# ============================================================

def plot_probe_gain_dB(
    t,
    probe_gain_dB,
    signal_power_input=None,
    signal_power_output=None,
    outfile: str | Path=None,
    show=False,
    figsize: tuple = (6, 4.0),
):
    fig, ax = plt.subplots(figsize=figsize)

    fig.set_tight_layout(True)

    ax.plot(
        t * 1e12,
        probe_gain_dB,
        label="Probe gain",
        zorder=3,
    )
    for signal_power, signal_label, color in zip([signal_power_input, signal_power_output], ["Signal input [a.u.]", "Signal output [a.u.]"], ["C1", "C2"]):
        if signal_power is not None:
            line_color= color
            fill_color=lighten_color(color)
            y_min, y_max = ax.get_ylim()
            P_min, P_max = min(signal_power), max(signal_power)
            signal_normalized = y_min + (signal_power - P_min) / (P_max - P_min) * (y_max - y_min) * 0.9
            ax.fill_between(
                t * 1e12, 
                y_min, 
                signal_normalized, 
                color=fill_color, 
                alpha=0.5,
                zorder=1,
            )
            ax.plot(
                t * 1e12, 
                signal_normalized, 
                color=line_color, 
                alpha=0.7, 
                label=signal_label,
                linewidth=0.8,
                # linestyle=':',
                zorder=2,
            )
            ax.set_ylim(ymin=y_min, ymax=y_max)


    ax.legend()

    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Probe gain (dB)")

    ax.set_title(f"SOA gain depletion and recovery")
    ax.grid()

    if show:
        fig.show()
    else:
        pass

    if outfile:
        fig.savefig(outfile)
        plt.close(fig)

    return fig, ax

# ============================================================
# Plot modal gain - losses
# ============================================================

@dataclass
class n_span_annotation:
    n_min: float
    n_max: float
    label: str | None = None
    color: str | None = None
    alpha: float = 0.5

@dataclass
class wavelength_annotation:
    wavelength: float
    label: str | None = None
    color: str | None = None
    alpha: float = 1.0

def plot_modal_gain_minus_alpha_mesh(
    N, 
    Lambdas, 
    M,
    title="gm(n,λ)-α",
    show = False,
    log=False,
    outfile: str | Path = None, 
    figsize: tuple = (4.0, 4.0),
    n_spans_annotations : Sequence[n_span_annotation] | n_span_annotation | None = None,
    wavelengths_annotations : Sequence[wavelength_annotation] | wavelength_annotation | None = None,
):
    fig, ax = plt.subplots(figsize=figsize)
    fig.set_tight_layout(True)

    vmin = np.min(M) if np.min(M) < 0 else -1000 # irrelevant number since there are no M values below 0
    vmax = np.max(M) if np.max(M) > 0 else +1000

    vmax_abs = np.max((vmin, vmax))

    linear_threshold = 10000
    linear_threshold_log = int(np.floor(np.log10(linear_threshold)))

    # COLORMAP

    if log:
        custom_norm = SymLogNorm(
            linthresh=linear_threshold,
            vmin=-vmax_abs,
            vmax=vmax_abs,
            base=10,
        )
    else:
        custom_norm=TwoSlopeNorm(vmin=vmin, vcenter=0., vmax=vmax)

    im = ax.pcolormesh(
        N, Lambdas, M,
        cmap="RdBu_r",
        norm=custom_norm,
        # vmin=-np.nanmax(-M),
        # vmax=np.nanmax(M),
        shading="auto",
    )

    ax.set_xscale("log")
    ax.set_title(title)

    fig.colorbar(im, ax=ax, label="m⁻¹")

    ax.set_xlabel("n")
    ax.set_ylabel("λ")

    # CONTORNOS

    if np.abs(vmax) > linear_threshold:
        positive_levels = 10 ** np.arange(linear_threshold_log - 1, np.floor(np.log10(np.abs(vmax))) + 1) 
    else:
        positive_levels = np.arange(linear_threshold/4, linear_threshold, linear_threshold/4)

    if np.abs(vmin) > linear_threshold:
        negative_levels = 10 ** np.arange(linear_threshold_log - 1, np.floor(np.log10(np.abs(vmin))) + 1) 
    else:
        negative_levels = np.arange(linear_threshold/4, linear_threshold, linear_threshold/4)

    levels = np.concatenate((-1 * negative_levels[::-1], positive_levels))
    
    cs1 = ax.contour(N, Lambdas, M, colors='k', linewidths=0.7, levels=levels)
    cs2 = ax.contour(N, Lambdas, M, colors='g', linewidths=1.2, levels=(0,))
    ax.clabel(cs1)
    ax.clabel(cs2)

    ax.tick_params(axis="x", labelrotation=45, which="both")

    # RANGOS DE N MARCADOS CON RECTANGULOS

    if n_spans_annotations is not None and not isinstance(n_spans_annotations, Sequence):
        n_spans_annotations = [n_spans_annotations]

    n_span_legend_handles = []

    if n_spans_annotations:
        for n_span in n_spans_annotations:
            ax.axvspan(
                n_span.n_min,
                n_span.n_max,
                # facecolor=to_rgba(n_span.color, alpha=n_span.alpha),
                facecolor="none",
                edgecolor=to_rgba(n_span.color, alpha=n_span.alpha),
                hatch="xxx",
                hatch_linewidth=0.5,
            )

            if n_span.label is not None:
                n_span_legend_handles.append(
                    Rectangle(
                        (0, 0), 1, 1,
                        # facecolor=to_rgba(n_span.color, alpha=n_span.alpha),
                        facecolor="none",
                        edgecolor=to_rgba(n_span.color, alpha=n_span.alpha),
                        label=n_span.label,
                        hatch="xxx",
                    )
                )

    # WAVELENGTH MARCADAS CON LINEAS HORIZONTALES

    if wavelengths_annotations is not None and not isinstance(wavelengths_annotations, Sequence):
        wavelengths_annotations = [wavelengths_annotations]

    wavelength_legend_handles = []

    if wavelengths_annotations:
        for wavelength in wavelengths_annotations:
            ax.axhline(
                wavelength.wavelength,
                color=wavelength.color,
                alpha=wavelength.alpha,
            )

            if wavelength.label is not None:
                wavelength_legend_handles.append(
                    Line2D(
                        [0], [0],
                        color=wavelength.color,
                        alpha=wavelength.alpha,
                        label=wavelength.label,
                    )
                )

    legend_handles = n_span_legend_handles + wavelength_legend_handles

    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.25),
            ncol=2,
        )

    fig.subplots_adjust(bottom=0.3)

    if outfile:
        fig.savefig(outfile)
        plt.close(fig)

    if show:
        fig.show()

    return fig, ax

def plot_modal_gain_minus_alpha(
    n_min, 
    n_max, 
    wavelength_min, 
    wavelength_max, 
    modal_gain: Callable[[float,float],float],
    alpha,
    n_n=50, 
    n_wavelength=50,
    title="gm(n,λ)-α",
    figsize=(6.0,4.0),
    n_spans_annotation : list[n_span_annotation] | n_span_annotation | None = None,
    wavelengths_annotation : list[wavelength_annotation] | wavelength_annotation | None = None,
    log=False,
    show=False,
    outfile=None,
):
    n_max_log10 = np.log10(n_max)
    n_min_log10 = np.log10(n_min) if n_min > 0 else 0

    ns_for_mesh = np.logspace(n_min_log10, n_max_log10, n_n)
    wavelengths_for_mesh = np.linspace(wavelength_min, wavelength_max, n_wavelength)

    Ns, WLs = np.meshgrid(ns_for_mesh, wavelengths_for_mesh)
    M = modal_gain(Ns, WLs) - alpha

    return plot_modal_gain_minus_alpha_mesh(Ns, WLs, M, title=title, show=show, outfile=outfile, figsize=figsize, log=log, n_spans_annotations=n_spans_annotation, wavelengths_annotations=wavelengths_annotation)

# ============================================================
# Plot pulse energy vs delta t
# ============================================================

@standard_x_vs_y_plot(default_title="Pulse energy vs. Δt", default_y_label="Energy [pJ]", default_x_label="Δt [ps]")
def plot_energy_vs_delta_t(delta_t, energy, ax: Axes):
    energy_uJ = np.array(energy)*1e12
    delta_t_ps = np.array(delta_t)*1e12
    ax.plot(delta_t_ps, energy_uJ, marker='s')

# ============================================================
# Plot pulse peak power vs delta t
# ============================================================

@standard_x_vs_y_plot(default_title="Pulse peak power vs. Δt", default_y_label="Peak power [mW]", default_x_label="Δt [ps]")
def plot_peak_power_vs_delta_t(delta_t, peak_power, ax: Axes):
    peak_power_mW = np.array(peak_power)*1e3
    delta_t_ps = np.array(delta_t)*1e12
    ax.plot(delta_t_ps, peak_power_mW, marker='s')

@standard_x_vs_y_plot(default_y_label='Power [W]', default_x_label='time [ps]')
def plot_input_output(
    input : np.ndarray, 
    output : np.ndarray,  
    t : np.ndarray, 
    ax : Axes = None,
    rasterized=False,
):

    plot_signal_output(
        t,
        input,
        label="Input",
        # outfile=save_dir / "forward_input_output.svg",
        ax=ax,
        show=False,
        rasterized=rasterized,
    )
    plot_signal_output(
        t,
        output,
        label="Output",
        # outfile=save_dir / "forward_input_output.svg",
        ax=ax,
        show=False,
        rasterized=rasterized,
    )

@standard_x_vs_y_plot(default_y_label='Power [W]', default_x_label='time [ps]', default_title='2 pulses input and output powers')
def plot_2_pulses(
    input_power_pulse_1 : np.ndarray,
    output_power_pulse_1 : np.ndarray,
    input_power_pulse_2 : np.ndarray,
    output_power_pulse_2 : np.ndarray,
    t : np.ndarray,
    ax : Axes = None,
    rasterized=False,
):
    # Forward input and output filtered at pulses wavelengths
    pulse_1_output_color = 'b'
    pulse_1_input_color = lighten_color(pulse_1_output_color)
    pulse_2_output_color = 'r'
    pulse_2_input_color = lighten_color(pulse_2_output_color)
    input_linestyle = '--'
    output_linestyle = '-'
    plot_signal_output(
        t,
        input_power_pulse_1,
        label="Input pulse 1",
        # outfile=save_dir / "forward_input_output.svg",
        linestyle=input_linestyle,
        color=pulse_1_input_color,
        ax=ax,
        show=False,
        rasterized=rasterized,
    )

    plot_signal_output(
        t,
        output_power_pulse_1,
        ax=ax,
        label="Output pulse 1",
        # outfile=save_dir / "forward_input_output.svg",
        color=pulse_1_output_color,
        linestyle=output_linestyle,
        show=False,
        rasterized=rasterized,
    )

    plot_signal_output(
        t,
        input_power_pulse_2,
        ax=ax,
        label="Input pulse 2",
        # outfile=save_dir / "forward_input_output.svg",
        linestyle=input_linestyle,
        color=pulse_2_input_color,
        show=False,
        rasterized=rasterized,
    )

    plot_signal_output(
        t,
        output_power_pulse_2,
        ax=ax,
        label="Output pulse 2",
        title="",
        color=pulse_2_output_color,
        linestyle=output_linestyle,
        show=False,
        rasterized=rasterized,
    )


@standard_x_vs_y_plot(default_y_label='Power [W]', default_x_label='t - t_peak_pulse_blocked [ps]', default_title='Filtered SOA output power')
def plot_filtered_pulse_delta_t_sweep(
    ts: list[np.ndarray],
    output_pulse_pass_powers: list[np.ndarray], 
    t_peaks_1: np.ndarray[float],
    t_peaks_2: np.ndarray[float],
    rasterized=False,
    pulse_id_pass : str = '2',
    ax : Axes = None,
):
    """
    ts: list[np.ndarray] 
        Times of the output power signal of the SOA after the filter
    output_pulse_pass_powers: list[np.ndarray], 
        Output power signals of the SOA after the filter which 
        lets through (passes) one pulse does not let through (blocks)
        another pulse, discriminating by wavelength
    t_peaks_1: np.ndarray[float],
        Time of the peaks of the pulse 1
    t_peaks_2: np.ndarray[float],
        Time of the peaks of the pulse 2
    pulse_id_pass : str = '2',
        Which pulse passes the filter. The other pulse is assumed to be blocked by the filter
    """
    pulse_id_filtered_blocked : str = '2' if pulse_id_pass == '1' else '1'
    delta_t_peaks = t_peaks_2 - t_peaks_1
    t_peaks_pulse_blocked = t_peaks_2 if pulse_id_pass == '1' else t_peaks_1
    t_peaks_pulse_pass = t_peaks_1 if pulse_id_pass == '1' else t_peaks_2

    # Forward input and output filtered at pulses wavelengths
    t_peak_pass_linestyle = '--'
    t_peak_blocked_linestyle = ':'

    t_peak_pass_linewidth = 1.0
    t_peak_blocked_linewidth = 1.0
    
    pulse_blocked_color = 'k'

    output_linestyle = '-'

    ax.axvline(0, color=pulse_blocked_color, linewidth=t_peak_blocked_linewidth, linestyle=t_peak_blocked_linestyle)

    input_output_handles = [
        Line2D([0], [0], color=pulse_blocked_color, linestyle=t_peak_blocked_linestyle, linewidth=t_peak_blocked_linewidth, label=f"t_peak pulse {pulse_id_filtered_blocked}"),
        Line2D([0], [0], color='k', linestyle=t_peak_pass_linestyle, linewidth=t_peak_pass_linewidth, label=f"t_peak pulse {pulse_id_pass}"),
    ]

    legend_input_output = ax.legend(
        handles=input_output_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
    )
    # Preserve the first legend
    ax.add_artist(legend_input_output)

    delta_t_handles = []

    for i, (
            t, 
            output_pulse_power_filtered_pass, 
            delta_t_peak,
            t_peak_filtered_blocked,
            t_peak_filtered_pass,
        ) in enumerate(zip(
            ts,
            output_pulse_pass_powers, 
            delta_t_peaks,
            t_peaks_pulse_blocked,
            t_peaks_pulse_pass,
        )
    ):
        color_idx = i % 10
        pulse_pass_output_color = f'C{color_idx}'
        
        delta_t_handles.append(
            Line2D([0], [0], color=pulse_pass_output_color, lw=t_peak_pass_linewidth, label=f"Δt={delta_t_peak*1e12:.0f} ps")
        )
        plot_signal_output(
            t - t_peak_filtered_blocked,
            output_pulse_power_filtered_pass,
            ax=ax,
            linestyle=output_linestyle,
            color=pulse_pass_output_color,
            xlabel=f"t - t_{pulse_id_filtered_blocked}",
            rasterized=rasterized,
            show=False,
        )
        ax.axvline(x=(t_peak_filtered_pass - t_peak_filtered_blocked)*1e12, color=pulse_pass_output_color, linewidth=t_peak_pass_linewidth, linestyle=t_peak_pass_linestyle)
    
    ax.legend(
        handles=delta_t_handles,
        loc="lower left",
        bbox_to_anchor=(1.02, 0.0),
    )

    ax.figure.tight_layout()
