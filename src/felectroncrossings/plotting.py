"""Publication-friendly eigenvalue spectrum plots."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .models import SpectrumResult


def plot_spectrum(
    spectrum: SpectrumResult,
    *,
    title: str | None = None,
    x_axis: str = "energy",
    reference: str = "zero_field",
    show_gap_panel: bool = True,
):
    """Plot all eigenvalues and mark accepted crossings.

    Parameters
    ----------
    x_axis:
        ``"energy"`` for Eb in meV or ``"tesla"`` when a Landé factor is known.
    reference:
        ``"absolute"`` for raw eigenvalues, ``"zero_field"`` for
        E_i(Eb)-E_0(0), or ``"ground"`` for E_i(Eb)-E_0(Eb).
    """

    if x_axis == "tesla":
        if spectrum.field_tesla is None:
            raise ValueError("Tesla output requires a known positive Landé factor.")
        x = spectrum.field_tesla
        xlabel = "Magnetic field (T)"
        event_x = [event.field_tesla for event in spectrum.events]
    elif x_axis == "energy":
        x = spectrum.field_energy_meV
        xlabel = r"Field-energy scale $E_b$ (meV)"
        event_x = [event.field_energy_meV for event in spectrum.events]
    else:
        raise ValueError("x_axis must be 'energy' or 'tesla'.")

    if reference == "absolute":
        energies = spectrum.eigenvalues_meV
        ylabel = "Energy eigenvalue (meV)"
    elif reference == "zero_field":
        energies = spectrum.zero_field_shifted_meV
        ylabel = r"$E_i(E_b)-E_0(0)$ (meV)"
    elif reference == "ground":
        energies = spectrum.ground_referenced_meV
        ylabel = r"$E_i(E_b)-E_0(E_b)$ (meV)"
    else:
        raise ValueError("reference must be 'absolute', 'zero_field', or 'ground'.")

    if show_gap_panel:
        fig, axes = plt.subplots(
            2,
            1,
            figsize=(8.5, 7.5),
            sharex=True,
            gridspec_kw={"height_ratios": [2.5, 1.0]},
        )
        spectrum_axis, gap_axis = axes
    else:
        fig, spectrum_axis = plt.subplots(figsize=(8.5, 5.5))
        axes = np.asarray([spectrum_axis])
        gap_axis = None

    for level in range(energies.shape[1]):
        spectrum_axis.plot(x, energies[:, level], linewidth=1.35)

    for event, position in zip(spectrum.events, event_x, strict=True):
        if position is None:
            continue
        spectrum_axis.axvline(position, linestyle="--", linewidth=1.1)
        spectrum_axis.annotate(
            f"{event.transition_type}\n{event.gap_min_meV:.3g} meV",
            xy=(position, 0.04),
            xycoords=("data", "axes fraction"),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
            rotation=90,
            va="bottom",
        )

    spectrum_axis.set_ylabel(ylabel)
    direction = "".join(
        str(int(v)) if float(v).is_integer() else f"{v:g}"
        for v in spectrum.direction_vector
    )
    spectrum_axis.set_title(
        title or f"CEF eigenvalue spectrum, field [{direction}]"
    )

    if gap_axis is not None:
        gap_axis.plot(x, spectrum.ground_gap_meV, linewidth=1.6, label=r"$E_1-E_0$")
        response = spectrum.response
        normalized = response / np.nanmax(response) if np.nanmax(response) > 0 else response
        response_axis = gap_axis.twinx()
        response_axis.plot(
            x,
            normalized,
            linestyle=":",
            linewidth=1.2,
            label="normalized response",
        )
        for position in event_x:
            if position is not None:
                gap_axis.axvline(position, linestyle="--", linewidth=1.0)
        gap_axis.set_ylabel(r"$E_1-E_0$ (meV)")
        response_axis.set_ylabel("Normalized response")
        response_axis.set_ylim(0.0, 1.0)
        gap_axis.set_xlabel(xlabel)

        handles1, labels1 = gap_axis.get_legend_handles_labels()
        handles2, labels2 = response_axis.get_legend_handles_labels()
        gap_axis.legend(handles1 + handles2, labels1 + labels2, loc="best")
    else:
        spectrum_axis.set_xlabel(xlabel)

    fig.tight_layout()
    return fig, axes
