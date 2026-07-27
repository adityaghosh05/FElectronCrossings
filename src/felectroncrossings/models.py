"""Result data models and serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray


@dataclass(frozen=True)
class CrossingEvent:
    direction: str
    direction_vector: tuple[float, float, float]
    event_number: int
    field_energy_meV: float
    field_tesla: float | None
    response_peak_field_meV: float
    gap_min_meV: float
    transition_type: str
    response_peak: float
    peak_to_background: float
    polarization_change: float
    polarization_jump: float
    gap_recovery_meV: float


@dataclass
class SpectrumResult:
    direction: str
    direction_vector: tuple[float, float, float]
    field_energy_meV: NDArray[np.float64]
    field_tesla: NDArray[np.float64] | None
    eigenvalues_meV: NDArray[np.float64]
    zero_field_shifted_meV: NDArray[np.float64]
    ground_referenced_meV: NDArray[np.float64]
    polarization: NDArray[np.float64]
    ground_gap_meV: NDArray[np.float64]
    response: NDArray[np.float64]
    events: list[CrossingEvent] = field(default_factory=list)


@dataclass
class AnalysisResult:
    parameters: dict[str, float]
    raw_parameters: dict[str, float]
    symmetry: str
    crossings: pd.DataFrame
    spectra: dict[str, SpectrumResult]
    metadata: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    def save(self, directory: str | Path, *, save_plots: bool = True) -> Path:
        """Save tables, arrays, metadata, and spectrum figures."""

        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)

        self.crossings.to_csv(output / "crossings.csv", index=False)
        (output / "parameters.json").write_text(
            json.dumps(
                {
                    "raw_parameters_meV": self.raw_parameters,
                    "parameters_meV": self.parameters,
                    "symmetry": self.symmetry,
                    "warnings": self.warnings,
                },
                indent=2,
                sort_keys=True,
            )
        )
        (output / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, sort_keys=True, default=str)
        )

        for label, spectrum in self.spectra.items():
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
            np.savez_compressed(
                output / f"spectrum_{safe}.npz",
                direction_vector=np.asarray(spectrum.direction_vector),
                field_energy_meV=spectrum.field_energy_meV,
                field_tesla=(
                    spectrum.field_tesla
                    if spectrum.field_tesla is not None
                    else np.asarray([], dtype=float)
                ),
                eigenvalues_meV=spectrum.eigenvalues_meV,
                zero_field_shifted_meV=spectrum.zero_field_shifted_meV,
                ground_referenced_meV=spectrum.ground_referenced_meV,
                polarization=spectrum.polarization,
                ground_gap_meV=spectrum.ground_gap_meV,
                response=spectrum.response,
            )

        if save_plots:
            from .plotting import plot_spectrum

            for label, spectrum in self.spectra.items():
                safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
                fig, _ = plot_spectrum(spectrum, title=self.metadata.get("title"))
                fig.savefig(
                    output / f"spectrum_{safe}.png",
                    dpi=220,
                    bbox_inches="tight",
                )
                import matplotlib.pyplot as plt

                plt.close(fig)

        return output
