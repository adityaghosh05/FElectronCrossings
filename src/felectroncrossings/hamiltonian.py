"""CEF Hamiltonian construction."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .operators import OperatorSet
from .symmetry import ALL_PARAMETERS, normalize_parameters

ComplexMatrix = NDArray[np.complex128]


def build_cef_hamiltonian(
    parameters: dict[str, float],
    operators: OperatorSet,
) -> ComplexMatrix:
    """Build H_CEF = sum B_lm O_lm in meV."""

    normalized = normalize_parameters(parameters)
    H0 = np.zeros_like(operators.identity, dtype=complex)

    for name in ALL_PARAMETERS:
        H0 += normalized[name] * operators.stevens[name]

    if not np.allclose(H0, H0.conj().T, atol=1e-10):
        error = float(np.max(np.abs(H0 - H0.conj().T)))
        raise ValueError(f"CEF Hamiltonian is not Hermitian; maximum error={error:.3e}.")

    return H0


def grouped_levels(
    H0: ComplexMatrix,
    *,
    tolerance_mev: float = 1e-7,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Return distinct zero-field energies and their degeneracies."""

    values = np.linalg.eigvalsh(H0).real
    values = np.sort(values - values[0])

    levels: list[float] = []
    degeneracies: list[int] = []
    for value in values:
        if not levels or abs(value - levels[-1]) > tolerance_mev:
            levels.append(float(value))
            degeneracies.append(1)
        else:
            degeneracies[-1] += 1

    return np.asarray(levels), np.asarray(degeneracies, dtype=int)
