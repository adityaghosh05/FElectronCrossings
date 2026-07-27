"""High-level FElectronCrossings workflow."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .crossings import (
    CrossingConfig,
    DEFAULT_DIRECTIONS,
    analyze_direction,
    events_dataframe,
)
from .hamiltonian import build_cef_hamiltonian, grouped_levels
from .models import AnalysisResult
from .operators import OperatorSet, real_stevens_operators
from .plotting import plot_spectrum
from .pycrystalfield_io import parameters_from_cif
from .symmetry import normalize_parameters, project_parameters

MU_B_MEV_PER_T = 5.7883818060e-2

ION_DEFAULTS: dict[str, tuple[float, float]] = {
    "ce3+": (2.5, 6.0 / 7.0),
    "yb3+": (3.5, 8.0 / 7.0),
}


def _ion_key(ion: str) -> str:
    return str(ion).strip().lower().replace(" ", "")


class FElectronCrossings:
    """Analyze field-induced CEF crossings from one parameter set."""

    def __init__(
        self,
        *,
        parameters: Mapping[str, float],
        symmetry: str,
        ion: str = "Ce3+",
        J: float | None = None,
        g_j: float | None = None,
        source: str = "stevens",
        source_metadata: Mapping[str, Any] | None = None,
        enforce_symmetry: bool = True,
        enforce_cubic_relation: bool = False,
        symmetry_tolerance_mev: float = 1e-8,
        title: str | None = None,
    ) -> None:
        ion_defaults = ION_DEFAULTS.get(_ion_key(ion))
        if J is None:
            if ion_defaults is None:
                raise ValueError(
                    f"No default J is known for {ion!r}; provide J explicitly."
                )
            J = ion_defaults[0]
        if g_j is None and ion_defaults is not None:
            g_j = ion_defaults[1]

        if float(J) != 2.5:
            raise NotImplementedError(
                "FElectronCrossings 0.1 currently targets the validated "
                "Ce3+ J=5/2 rank-2/rank-4 workflow. The internal operator "
                "builder is generic, but rank-6 terms and ion-specific "
                "validation must be added before other J values are supported."
            )

        raw_parameters = normalize_parameters(dict(parameters))
        projected, messages, spec = project_parameters(
            raw_parameters,
            symmetry,
            enforce=enforce_symmetry,
            tolerance_mev=symmetry_tolerance_mev,
            enforce_cubic_relation=enforce_cubic_relation,
        )

        self.raw_parameters = raw_parameters
        self.parameters = projected
        self.symmetry = spec.canonical
        self.symmetry_family = spec.family
        self.symmetry_notes = spec.notes
        self.symmetry_warnings = messages
        self.ion = ion
        self.J = float(J)
        self.g_j = float(g_j) if g_j is not None else None
        self.source = source
        self.source_metadata = dict(source_metadata or {})
        self.title = title
        self.operators: OperatorSet = real_stevens_operators(self.J)
        self.H0 = build_cef_hamiltonian(self.parameters, self.operators)

    @classmethod
    def from_stevens(
        cls,
        *,
        parameters: Mapping[str, float],
        symmetry: str,
        ion: str = "Ce3+",
        J: float | None = None,
        g_j: float | None = None,
        **kwargs: Any,
    ) -> "FElectronCrossings":
        """Create an analysis from user-supplied Stevens coefficients in meV."""

        return cls(
            parameters=parameters,
            symmetry=symmetry,
            ion=ion,
            J=J,
            g_j=g_j,
            source="stevens",
            **kwargs,
        )

    @classmethod
    def from_cif(
        cls,
        cif_path: str | Path,
        *,
        ion: str,
        symmetry: str,
        J: float | None = None,
        g_j: float | None = None,
        import_cif_kwargs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> "FElectronCrossings":
        """Estimate coefficients from a CIF file using PyCrystalField."""

        parameters, metadata = parameters_from_cif(
            cif_path,
            ion=ion,
            import_cif_kwargs=dict(import_cif_kwargs or {}),
        )
        return cls(
            parameters=parameters,
            symmetry=symmetry,
            ion=ion,
            J=J,
            g_j=g_j,
            source="pycrystalfield_cif",
            source_metadata=metadata,
            **kwargs,
        )

    def zero_field_levels(
        self,
        *,
        tolerance_mev: float = 1e-7,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return zero-field distinct levels and degeneracies."""

        return grouped_levels(self.H0, tolerance_mev=tolerance_mev)

    def run(
        self,
        *,
        directions: Mapping[str, tuple[float, float, float]] | None = None,
        eb_max_mev: float = 50.0,
        plot_points: int = 5001,
        config: CrossingConfig | None = None,
    ) -> AnalysisResult:
        """Analyze all requested directions and return tables plus spectra."""

        if eb_max_mev <= 0:
            raise ValueError("eb_max_mev must be positive.")
        if plot_points < 3:
            raise ValueError("plot_points must be at least 3.")

        selected_directions = dict(directions or DEFAULT_DIRECTIONS)
        if not selected_directions:
            raise ValueError("At least one field direction is required.")

        settings = config or CrossingConfig()
        spectra = {}
        for label, direction in selected_directions.items():
            vector = tuple(float(x) for x in direction)
            if len(vector) != 3:
                raise ValueError(f"Direction {label!r} must contain three components.")
            spectra[str(label)] = analyze_direction(
                self.H0,
                self.operators,
                str(label),
                vector,
                eb_max_mev=float(eb_max_mev),
                plot_points=int(plot_points),
                g_j=self.g_j,
                mu_b_mev_per_t=MU_B_MEV_PER_T,
                config=settings,
            )

        levels, degeneracies = self.zero_field_levels()
        metadata = {
            "title": self.title,
            "source": self.source,
            "source_metadata": self.source_metadata,
            "ion": self.ion,
            "J": self.J,
            "g_j": self.g_j,
            "mu_B_meV_per_T": MU_B_MEV_PER_T,
            "symmetry": self.symmetry,
            "symmetry_family": self.symmetry_family,
            "symmetry_notes": self.symmetry_notes,
            "field_hamiltonian": "H(Eb) = H_CEF - Eb J_n",
            "eb_max_meV": float(eb_max_mev),
            "plot_points": int(plot_points),
            "crossing_config": asdict(settings),
            "zero_field_levels_meV": levels.tolist(),
            "zero_field_degeneracies": degeneracies.tolist(),
        }

        return AnalysisResult(
            parameters=dict(self.parameters),
            raw_parameters=dict(self.raw_parameters),
            symmetry=self.symmetry,
            crossings=events_dataframe(spectra),
            spectra=spectra,
            metadata=metadata,
            warnings=list(self.symmetry_warnings),
        )

    def plot_spectrum(
        self,
        direction: str,
        *,
        result: AnalysisResult | None = None,
        eb_max_mev: float = 50.0,
        plot_points: int = 5001,
        config: CrossingConfig | None = None,
        **plot_kwargs: Any,
    ):
        """Plot one direction, reusing an AnalysisResult when supplied."""

        if result is None:
            defaults = DEFAULT_DIRECTIONS
            if direction not in defaults:
                raise KeyError(
                    f"Direction {direction!r} is not a default direction. "
                    "Run with an explicit directions dictionary first."
                )
            result = self.run(
                directions={direction: defaults[direction]},
                eb_max_mev=eb_max_mev,
                plot_points=plot_points,
                config=config,
            )

        try:
            spectrum = result.spectra[direction]
        except KeyError as exc:
            raise KeyError(
                f"Direction {direction!r} is not present in the supplied result."
            ) from exc

        return plot_spectrum(
            spectrum,
            title=self.title,
            **plot_kwargs,
        )
