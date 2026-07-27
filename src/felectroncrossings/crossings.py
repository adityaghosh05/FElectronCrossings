"""Directional spectrum scanning and transition detection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from .models import CrossingEvent, SpectrumResult
from .operators import OperatorSet, directional_operator

DEFAULT_DIRECTIONS: dict[str, tuple[float, float, float]] = {
    "001": (0.0, 0.0, 1.0),
    "100": (1.0, 0.0, 0.0),
    "110": (1.0, 1.0, 0.0),
    "111": (1.0, 1.0, 1.0),
}


@dataclass(frozen=True)
class CrossingConfig:
    """Numerical and classification settings for crossing detection."""

    coarse_points: int = 2501
    dense_low_field_max_mev: float = 2.0
    dense_low_field_points: int = 4001
    refine_half_width_mev: float = 0.45
    refine_points: int = 2401
    minimum_field_mev: float = 1e-6
    response_exclusion_mev: float = 5e-2
    direct_gap_tolerance_mev: float = 5e-2
    minimum_candidate_separation_mev: float = 0.30
    merge_event_separation_mev: float = 0.12
    response_candidate_fraction: float = 0.05


def scan_spectrum(
    H0: NDArray[np.complex128],
    operators: OperatorSet,
    direction: tuple[float, float, float],
    field_grid_mev: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Diagonalize H0 - Eb Jn over a field-energy grid."""

    grid = np.asarray(field_grid_mev, dtype=float)
    Jn = directional_operator(operators, direction)

    H_stack = H0[None, :, :] - grid[:, None, None] * Jn[None, :, :]
    eigenvalues, eigenvectors = np.linalg.eigh(H_stack)

    polarization = np.einsum(
        "gik,ij,gjk->gk",
        eigenvectors.conj(),
        Jn,
        eigenvectors,
        optimize=True,
    ).real

    return eigenvalues.real, polarization


def _local_candidate_indices(
    grid: NDArray[np.float64],
    gap: NDArray[np.float64],
    response: NDArray[np.float64],
    config: CrossingConfig,
) -> NDArray[np.int64]:
    gap_valid = grid > config.minimum_field_mev
    gap_minima = np.where(
        gap_valid[1:-1]
        & (gap[1:-1] <= gap[:-2])
        & (gap[1:-1] <= gap[2:])
        & ((gap[1:-1] < gap[:-2]) | (gap[1:-1] < gap[2:]))
    )[0] + 1

    response_valid = grid > config.response_exclusion_mev
    response_maximum = (
        float(np.nanmax(response[response_valid])) if np.any(response_valid) else 0.0
    )
    response_peaks = np.where(
        response_valid[1:-1]
        & (response[1:-1] > response[:-2])
        & (response[1:-1] >= response[2:])
        & (
            response[1:-1]
            >= config.response_candidate_fraction * response_maximum
        )
    )[0] + 1

    return np.unique(np.concatenate([gap_minima, response_peaks])).astype(int)


def _cluster_fields(
    fields: NDArray[np.float64],
    minimum_separation: float,
) -> list[float]:
    ordered = sorted(float(value) for value in fields)
    if not ordered:
        return []

    clusters = [[ordered[0]]]
    for value in ordered[1:]:
        if value - clusters[-1][-1] <= minimum_separation:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return [float(np.mean(cluster)) for cluster in clusters]


def detect_transitions(
    H0: NDArray[np.complex128],
    operators: OperatorSet,
    direction_label: str,
    direction: tuple[float, float, float],
    *,
    eb_max_mev: float,
    g_j: float | None,
    config: CrossingConfig,
    mu_b_mev_per_t: float,
) -> tuple[list[CrossingEvent], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Detect and refine direct or avoided ground-state crossings."""

    global_grid = np.linspace(0.0, eb_max_mev, config.coarse_points)
    dense_upper = min(float(eb_max_mev), config.dense_low_field_max_mev)
    dense_grid = np.linspace(0.0, dense_upper, config.dense_low_field_points)
    coarse_grid = np.unique(np.concatenate([global_grid, dense_grid]))

    coarse_evals, coarse_polarization = scan_spectrum(
        H0, operators, direction, coarse_grid
    )
    coarse_gap = coarse_evals[:, 1] - coarse_evals[:, 0]
    ground_polarization = coarse_polarization[:, 0]
    coarse_response = np.abs(np.gradient(ground_polarization, coarse_grid))

    candidate_indices = _local_candidate_indices(
        coarse_grid, coarse_gap, coarse_response, config
    )
    candidate_fields = _cluster_fields(
        coarse_grid[candidate_indices],
        config.minimum_candidate_separation_mev,
    )

    background_mask = coarse_grid > config.minimum_field_mev
    response_background = float(np.nanmedian(coarse_response[background_mask]))
    Jn = directional_operator(operators, direction)

    def gap_at(field_mev: float) -> float:
        values = np.linalg.eigvalsh(H0 - float(field_mev) * Jn).real
        return float(values[1] - values[0])

    accepted: list[dict[str, float | str]] = []

    for candidate in candidate_fields:
        half_width = min(
            config.refine_half_width_mev,
            max(0.45 * candidate, 5e-4),
        )
        lower = max(config.minimum_field_mev, candidate - half_width)
        upper = min(eb_max_mev, candidate + half_width)
        if upper <= lower:
            continue

        refine_grid = np.linspace(lower, upper, config.refine_points)
        refine_evals, refine_polarization = scan_spectrum(
            H0, operators, direction, refine_grid
        )
        refine_gap = refine_evals[:, 1] - refine_evals[:, 0]
        refine_ground_polarization = refine_polarization[:, 0]
        refine_response = np.abs(
            np.gradient(refine_ground_polarization, refine_grid)
        )

        gap_index = int(np.nanargmin(refine_gap))
        response_index = int(np.nanargmax(refine_response))
        gap_minimum = float(refine_gap[gap_index])
        field_gap_minimum = float(refine_grid[gap_index])

        scalar_left_index = max(gap_index - 2, 0)
        scalar_right_index = min(gap_index + 2, len(refine_grid) - 1)
        scalar_left = float(refine_grid[scalar_left_index])
        scalar_right = float(refine_grid[scalar_right_index])

        if scalar_right > scalar_left:
            optimized = minimize_scalar(
                gap_at,
                bounds=(scalar_left, scalar_right),
                method="bounded",
                options={"xatol": 1e-12, "maxiter": 500},
            )
            if optimized.success and optimized.fun <= gap_minimum:
                field_gap_minimum = float(optimized.x)
                gap_minimum = float(optimized.fun)

        response_peak_field = float(refine_grid[response_index])
        response_peak = float(refine_response[response_index])
        gap_recovery = float(
            min(refine_gap[0], refine_gap[-1]) - gap_minimum
        )
        polarization_change = float(
            np.nanmax(refine_ground_polarization)
            - np.nanmin(refine_ground_polarization)
        )
        polarization_jump = float(
            np.nanmax(np.abs(np.diff(refine_ground_polarization)))
        )
        peak_to_background = response_peak / (response_background + 1e-10)
        interior = 0 < gap_index < len(refine_grid) - 1

        is_direct = (
            interior
            and gap_minimum < config.direct_gap_tolerance_mev
            and gap_recovery > 1e-5
            and (polarization_change > 0.05 or peak_to_background > 3.0)
        )
        is_avoided = (
            interior
            and gap_minimum >= config.direct_gap_tolerance_mev
            and gap_recovery > 0.002
            and polarization_change > 0.15
            and peak_to_background > 4.0
        )

        if not (is_direct or is_avoided):
            continue

        accepted.append(
            {
                "field_energy_meV": field_gap_minimum,
                "response_peak_field_meV": response_peak_field,
                "gap_min_meV": gap_minimum,
                "transition_type": "direct" if is_direct else "avoided",
                "response_peak": response_peak,
                "peak_to_background": peak_to_background,
                "polarization_change": polarization_change,
                "polarization_jump": polarization_jump,
                "gap_recovery_meV": gap_recovery,
            }
        )

    accepted.sort(key=lambda event: float(event["field_energy_meV"]))
    merged: list[dict[str, float | str]] = []
    for event in accepted:
        if (
            merged
            and float(event["field_energy_meV"])
            - float(merged[-1]["field_energy_meV"])
            < config.merge_event_separation_mev
        ):
            previous = merged[-1]
            if (
                float(event["gap_min_meV"]) < float(previous["gap_min_meV"])
                or (
                    np.isclose(event["gap_min_meV"], previous["gap_min_meV"])
                    and float(event["response_peak"])
                    > float(previous["response_peak"])
                )
            ):
                merged[-1] = event
        else:
            merged.append(event)

    direction_tuple = tuple(float(x) for x in direction)
    events: list[CrossingEvent] = []
    for number, event in enumerate(merged, start=1):
        field_mev = float(event["field_energy_meV"])
        field_tesla = (
            field_mev / (g_j * mu_b_mev_per_t)
            if g_j is not None and g_j > 0
            else None
        )
        events.append(
            CrossingEvent(
                direction=direction_label,
                direction_vector=direction_tuple,
                event_number=number,
                field_energy_meV=field_mev,
                field_tesla=field_tesla,
                response_peak_field_meV=float(event["response_peak_field_meV"]),
                gap_min_meV=float(event["gap_min_meV"]),
                transition_type=str(event["transition_type"]),
                response_peak=float(event["response_peak"]),
                peak_to_background=float(event["peak_to_background"]),
                polarization_change=float(event["polarization_change"]),
                polarization_jump=float(event["polarization_jump"]),
                gap_recovery_meV=float(event["gap_recovery_meV"]),
            )
        )

    return events, coarse_grid, coarse_evals, coarse_polarization


def analyze_direction(
    H0: NDArray[np.complex128],
    operators: OperatorSet,
    direction_label: str,
    direction: tuple[float, float, float],
    *,
    eb_max_mev: float,
    plot_points: int,
    g_j: float | None,
    mu_b_mev_per_t: float,
    config: CrossingConfig,
) -> SpectrumResult:
    """Compute the plotted spectrum and the refined transition list."""

    plot_grid = np.linspace(0.0, eb_max_mev, int(plot_points))
    eigenvalues, polarization = scan_spectrum(
        H0, operators, direction, plot_grid
    )

    zero_field_ground = float(np.linalg.eigvalsh(H0).real[0])
    zero_field_shifted = eigenvalues - zero_field_ground
    ground_referenced = eigenvalues - eigenvalues[:, [0]]
    gap = eigenvalues[:, 1] - eigenvalues[:, 0]
    response = np.abs(np.gradient(polarization[:, 0], plot_grid))

    events, _, _, _ = detect_transitions(
        H0,
        operators,
        direction_label,
        direction,
        eb_max_mev=eb_max_mev,
        g_j=g_j,
        config=config,
        mu_b_mev_per_t=mu_b_mev_per_t,
    )

    field_tesla = (
        plot_grid / (g_j * mu_b_mev_per_t)
        if g_j is not None and g_j > 0
        else None
    )

    return SpectrumResult(
        direction=direction_label,
        direction_vector=tuple(float(x) for x in direction),
        field_energy_meV=plot_grid,
        field_tesla=field_tesla,
        eigenvalues_meV=eigenvalues,
        zero_field_shifted_meV=zero_field_shifted,
        ground_referenced_meV=ground_referenced,
        polarization=polarization,
        ground_gap_meV=gap,
        response=response,
        events=events,
    )


def events_dataframe(spectra: dict[str, SpectrumResult]) -> pd.DataFrame:
    rows = []
    for spectrum in spectra.values():
        for event in spectrum.events:
            rows.append(
                {
                    "direction": event.direction,
                    "direction_x": event.direction_vector[0],
                    "direction_y": event.direction_vector[1],
                    "direction_z": event.direction_vector[2],
                    "event_number": event.event_number,
                    "field_energy_meV": event.field_energy_meV,
                    "field_tesla": event.field_tesla,
                    "gap_min_meV": event.gap_min_meV,
                    "transition_type": event.transition_type,
                    "response_peak_field_meV": event.response_peak_field_meV,
                    "response_peak": event.response_peak,
                    "peak_to_background": event.peak_to_background,
                    "polarization_change": event.polarization_change,
                    "polarization_jump": event.polarization_jump,
                    "gap_recovery_meV": event.gap_recovery_meV,
                }
            )

    columns = [
        "direction",
        "direction_x",
        "direction_y",
        "direction_z",
        "event_number",
        "field_energy_meV",
        "field_tesla",
        "gap_min_meV",
        "transition_type",
        "response_peak_field_meV",
        "response_peak",
        "peak_to_background",
        "polarization_change",
        "polarization_jump",
        "gap_recovery_meV",
    ]
    return pd.DataFrame(rows, columns=columns)
