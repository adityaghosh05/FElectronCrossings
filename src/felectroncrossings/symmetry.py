"""Point-group normalization and real-Stevens parameter projection."""

from __future__ import annotations

from dataclasses import dataclass
import re
import warnings

ALL_PARAMETERS = ("B20", "B21", "B22", "B40", "B41", "B42", "B43", "B44")


@dataclass(frozen=True)
class SymmetrySpec:
    canonical: str
    family: str
    allowed: frozenset[str]
    cubic_relation: bool = False
    notes: str = ""


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


_SPECS = {
    "cubic": SymmetrySpec(
        canonical="Oh",
        family="cubic",
        allowed=frozenset({"B40", "B44"}),
        cubic_relation=True,
        notes="Real rank-4 cubic model with B44 = 5 B40.",
    ),
    "tetragonal": SymmetrySpec(
        canonical="D4h",
        family="tetragonal",
        allowed=frozenset({"B20", "B40", "B44"}),
    ),
    "trigonal": SymmetrySpec(
        canonical="D3d",
        family="trigonal",
        allowed=frozenset({"B20", "B40", "B43"}),
    ),
    "hexagonal": SymmetrySpec(
        canonical="D6h",
        family="hexagonal",
        allowed=frozenset({"B20", "B40"}),
        notes="For J=5/2, rank-6 terms vanish.",
    ),
    "orthorhombic": SymmetrySpec(
        canonical="D2h",
        family="orthorhombic",
        allowed=frozenset({"B20", "B22", "B40", "B42", "B44"}),
    ),
    "low": SymmetrySpec(
        canonical="C1",
        family="low_symmetry",
        allowed=frozenset(ALL_PARAMETERS),
        notes="Version 0.1 supports real tesseral coefficients only.",
    ),
    "axial": SymmetrySpec(
        canonical="Cinfv",
        family="axial",
        allowed=frozenset({"B20", "B40"}),
    ),
}

_ALIASES = {
    # cubic
    **{k: "cubic" for k in ("oh", "o", "td", "t", "th", "cubic")},
    # tetragonal
    **{k: "tetragonal" for k in ("d4h", "d4", "c4v", "c4", "s4", "tetragonal")},
    # trigonal
    **{k: "trigonal" for k in ("d3d", "d3", "c3v", "c3", "s6", "trigonal")},
    # hexagonal
    **{k: "hexagonal" for k in ("d6h", "d6", "c6v", "c6", "c3h", "hexagonal")},
    # orthorhombic
    **{k: "orthorhombic" for k in ("d2h", "d2", "c2v", "orthorhombic", "rhombic")},
    # low symmetry
    **{k: "low" for k in (
        "c2h", "c2", "cs", "ci", "c1", "monoclinic", "triclinic", "low"
    )},
    # ideal axial
    **{k: "axial" for k in ("cinfv", "dinfh", "axial")},
}


def resolve_symmetry(symmetry: str) -> SymmetrySpec:
    """Resolve a common Schoenflies name or family alias."""

    key = _key(symmetry)
    try:
        family_key = _ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(sorted(_ALIASES))
        raise ValueError(
            f"Unsupported symmetry {symmetry!r}. Supported aliases include: {supported}"
        ) from exc
    return _SPECS[family_key]


def normalize_parameter_name(name: str) -> str:
    """Convert common coefficient labels such as B_4^3 or B43_meV to B43."""

    compact = re.sub(r"[^A-Za-z0-9+-]", "", str(name))
    compact = re.sub(r"mev$", "", compact, flags=re.IGNORECASE)
    match = re.search(r"[Bb]([246])([+-]?\d+)", compact)
    if not match:
        raise ValueError(f"Could not interpret Stevens parameter name {name!r}.")

    rank = int(match.group(1))
    order = int(match.group(2))
    if rank not in (2, 4):
        raise ValueError(
            f"Rank-{rank} is not supported in FElectronCrossings 0.1."
        )
    if order < 0:
        raise ValueError(
            "Negative-m/sine tesseral coefficients are not supported in version 0.1."
        )

    normalized = f"B{rank}{order}"
    if normalized not in ALL_PARAMETERS:
        raise ValueError(f"Unsupported real Stevens coefficient {normalized}.")
    return normalized


def normalize_parameters(parameters: dict[str, float]) -> dict[str, float]:
    """Normalize names, convert values to float, and fill missing coefficients."""

    normalized = {name: 0.0 for name in ALL_PARAMETERS}
    for name, value in parameters.items():
        key = normalize_parameter_name(name)
        numeric = float(value)
        if not (numeric == numeric):
            numeric = 0.0
        normalized[key] = numeric
    return normalized


def project_parameters(
    parameters: dict[str, float],
    symmetry: str,
    *,
    enforce: bool = True,
    tolerance_mev: float = 1e-8,
    enforce_cubic_relation: bool = False,
) -> tuple[dict[str, float], list[str], SymmetrySpec]:
    """Validate and optionally project coefficients into a symmetry family."""

    spec = resolve_symmetry(symmetry)
    raw = normalize_parameters(parameters)
    projected = dict(raw)
    messages: list[str] = []

    forbidden = {
        name: value
        for name, value in raw.items()
        if name not in spec.allowed and abs(value) > tolerance_mev
    }
    if forbidden:
        text = ", ".join(f"{name}={value:.6g}" for name, value in forbidden.items())
        messages.append(
            f"Coefficients forbidden by {spec.canonical} symmetry were supplied: {text}."
        )
        if enforce:
            for name in forbidden:
                projected[name] = 0.0

    if spec.cubic_relation:
        B40 = projected["B40"]
        B44 = projected["B44"]
        target = 5.0 * B40
        scale = max(1.0, abs(B44), abs(target))
        if abs(B44 - target) > max(tolerance_mev, 1e-7 * scale):
            messages.append(
                "Cubic relation check failed: expected B44 = 5 B40, "
                f"but B44={B44:.6g} meV and 5 B40={target:.6g} meV."
            )
            if enforce and enforce_cubic_relation:
                projected["B44"] = target
                messages.append("B44 was replaced by 5 B40.")

    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=2)

    return projected, messages, spec
