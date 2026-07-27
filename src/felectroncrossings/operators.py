"""Angular-momentum and real Stevens operators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

ComplexMatrix = NDArray[np.complex128]


@dataclass(frozen=True)
class OperatorSet:
    """Angular-momentum and Stevens matrices in descending |m_J> order."""

    J: float
    m_values: NDArray[np.float64]
    identity: ComplexMatrix
    Jx: ComplexMatrix
    Jy: ComplexMatrix
    Jz: ComplexMatrix
    stevens: dict[str, ComplexMatrix]


def _validate_j(J: float) -> float:
    J = float(J)
    two_j = 2.0 * J
    if J < 0 or not np.isclose(two_j, round(two_j), atol=1e-12):
        raise ValueError("J must be a non-negative integer or half-integer.")
    return J


def angular_momentum_operators(J: float) -> tuple[
    NDArray[np.float64], ComplexMatrix, ComplexMatrix, ComplexMatrix
]:
    """Return m values, Jx, Jy, and Jz in descending m order."""

    J = _validate_j(J)
    m_values = np.arange(J, -J - 1.0, -1.0, dtype=float)
    n_levels = m_values.size

    Jz = np.diag(m_values.astype(complex))
    J_plus = np.zeros((n_levels, n_levels), dtype=complex)

    for column, m_value in enumerate(m_values):
        raised = m_value + 1.0
        rows = np.where(np.isclose(m_values, raised))[0]
        if rows.size:
            row = int(rows[0])
            J_plus[row, column] = np.sqrt(
                J * (J + 1.0) - m_value * (m_value + 1.0)
            )

    J_minus = J_plus.conj().T
    Jx = 0.5 * (J_plus + J_minus)
    Jy = (J_plus - J_minus) / (2.0j)
    return m_values, Jx, Jy, Jz


def real_stevens_operators(J: float) -> OperatorSet:
    """Build the real rank-2 and rank-4 Stevens operators.

    The definitions follow the Hutchings/Stevens convention used by the
    original analysis notebooks. Rank-6 operators are intentionally not
    included in version 0.1.
    """

    J = _validate_j(J)
    m_values, Jx, Jy, Jz = angular_momentum_operators(J)
    n = m_values.size
    identity = np.eye(n, dtype=complex)

    J_plus = Jx + 1.0j * Jy
    J_minus = Jx - 1.0j * Jy
    X = J * (J + 1.0)

    Jz2 = Jz @ Jz
    Jz3 = Jz2 @ Jz
    Jz4 = Jz2 @ Jz2

    Jp2 = J_plus @ J_plus
    Jm2 = J_minus @ J_minus
    Jp3 = Jp2 @ J_plus
    Jm3 = Jm2 @ J_minus
    Jp4 = Jp3 @ J_plus
    Jm4 = Jm3 @ J_minus

    O20 = 3.0 * Jz2 - X * identity
    O21 = 0.25 * (
        (J_plus + J_minus) @ Jz + Jz @ (J_plus + J_minus)
    )
    O22 = 0.5 * (Jp2 + Jm2)

    O40 = (
        35.0 * Jz4
        - (30.0 * X - 25.0) * Jz2
        + (3.0 * X**2 - 6.0 * X) * identity
    )

    A41 = 7.0 * Jz3 - (3.0 * X + 1.0) * Jz
    O41 = 0.25 * (
        (J_plus + J_minus) @ A41 + A41 @ (J_plus + J_minus)
    )

    A42 = 7.0 * Jz2 - (X + 5.0) * identity
    O42 = 0.25 * ((Jp2 + Jm2) @ A42 + A42 @ (Jp2 + Jm2))
    O43 = 0.25 * ((Jp3 + Jm3) @ Jz + Jz @ (Jp3 + Jm3))
    O44 = 0.5 * (Jp4 + Jm4)

    stevens = {
        "B20": O20,
        "B21": O21,
        "B22": O22,
        "B40": O40,
        "B41": O41,
        "B42": O42,
        "B43": O43,
        "B44": O44,
    }

    for name, operator in stevens.items():
        if not np.allclose(operator, operator.conj().T, atol=1e-12):
            raise ValueError(f"{name} is not Hermitian.")

    return OperatorSet(
        J=J,
        m_values=m_values,
        identity=identity,
        Jx=Jx,
        Jy=Jy,
        Jz=Jz,
        stevens=stevens,
    )


def directional_operator(
    operators: OperatorSet,
    direction: tuple[float, float, float] | NDArray[np.float64],
) -> ComplexMatrix:
    """Return J projected along a nonzero Cartesian direction."""

    vector = np.asarray(direction, dtype=float)
    if vector.shape != (3,):
        raise ValueError("A field direction must contain exactly three components.")

    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("Field direction cannot be the zero vector.")

    unit = vector / norm
    Jn = unit[0] * operators.Jx + unit[1] * operators.Jy + unit[2] * operators.Jz
    return 0.5 * (Jn + Jn.conj().T)
