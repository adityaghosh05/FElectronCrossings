"""Optional PyCrystalField adapter for CIF point-charge estimates."""

from __future__ import annotations

import inspect
from pathlib import Path
import re
from typing import Any

import numpy as np

from .symmetry import normalize_parameter_name


class PyCrystalFieldError(RuntimeError):
    """Raised when the optional PyCrystalField workflow cannot be completed."""


def _import_pycrystalfield() -> Any:
    try:
        import PyCrystalField as cef  # type: ignore

        return cef
    except ImportError:
        try:
            import pycrystalfield as cef  # type: ignore

            return cef
        except ImportError as exc:
            raise ImportError(
                "CIF input requires PyCrystalField. Install it with:\n"
                "python -m pip install "
                "\"git+https://github.com/asche1/PyCrystalField.git@master\""
            ) from exc


def _object_score(obj: Any) -> int:
    names = set(dir(obj))
    score = 0
    for candidate in ("H", "B", "BnmLabels", "diagonalize", "eigenvalues"):
        if candidate in names:
            score += 1
    return score


def _select_cflevels(import_output: Any) -> Any:
    if isinstance(import_output, (tuple, list)):
        candidates = list(import_output)
    else:
        candidates = [import_output]

    if not candidates:
        raise PyCrystalFieldError("PyCrystalField.importCIF returned no objects.")

    ranked = sorted(candidates, key=_object_score, reverse=True)
    selected = ranked[0]
    if _object_score(selected) == 0:
        raise PyCrystalFieldError(
            "Could not identify a CFLevels-like object in importCIF output."
        )
    return selected


def _call_import_cif(
    cef: Any,
    cif_path: Path,
    ion: str,
    kwargs: dict[str, Any],
) -> Any:
    if not hasattr(cef, "importCIF"):
        raise PyCrystalFieldError("Installed PyCrystalField has no importCIF function.")

    import_cif = cef.importCIF
    attempts: list[tuple[str, Any]] = [
        ("positional ion", lambda: import_cif(str(cif_path), ion, **kwargs)),
        ("ion keyword", lambda: import_cif(str(cif_path), ion=ion, **kwargs)),
        ("mag_ion keyword", lambda: import_cif(str(cif_path), mag_ion=ion, **kwargs)),
    ]

    errors: list[str] = []
    for label, call in attempts:
        try:
            return call()
        except Exception as exc:  # PyCrystalField exposes several parser exceptions.
            errors.append(f"{label}: {type(exc).__name__}: {exc}")

    signature = "unavailable"
    try:
        signature = str(inspect.signature(import_cif))
    except Exception:
        pass

    joined = "\n".join(errors)
    raise PyCrystalFieldError(
        "All supported PyCrystalField.importCIF call patterns failed.\n"
        f"Detected signature: {signature}\n{joined}"
    )


def _normalize_pycf_label(label: Any) -> str:
    text = str(label)
    # PyCF commonly emits labels such as B_4^3.
    match = re.search(r"[Bb]_?([246])\^?([+-]?\d+)", text)
    if not match:
        return normalize_parameter_name(text)
    rank = int(match.group(1))
    order = int(match.group(2))
    if order < 0:
        raise ValueError(
            f"PyCrystalField returned sine/negative-m coefficient {text!r}; "
            "version 0.1 currently supports real nonnegative-m coefficients only."
        )
    return normalize_parameter_name(f"B{rank}{order}")


def extract_parameters(cflevels: Any) -> dict[str, float]:
    """Extract a Bnm dictionary from a PyCrystalField CFLevels-like object."""

    labels = getattr(cflevels, "BnmLabels", None)
    values = getattr(cflevels, "B", None)

    if labels is None or values is None:
        raise PyCrystalFieldError(
            "The selected PyCrystalField object does not expose BnmLabels and B."
        )

    labels = list(labels() if callable(labels) else labels)
    values = np.asarray(values() if callable(values) else values, dtype=float).ravel()

    if len(labels) != len(values):
        raise PyCrystalFieldError(
            f"PyCrystalField returned {len(labels)} labels but {len(values)} values."
        )

    parameters: dict[str, float] = {}
    unsupported: list[str] = []
    for label, value in zip(labels, values, strict=True):
        try:
            normalized = _normalize_pycf_label(label)
        except ValueError:
            unsupported.append(str(label))
            continue
        parameters[normalized] = float(value)

    if unsupported:
        raise PyCrystalFieldError(
            "The CIF model contains coefficients unsupported by version 0.1: "
            + ", ".join(unsupported)
        )
    if not parameters:
        raise PyCrystalFieldError("No supported Stevens coefficients were extracted.")

    return parameters


def parameters_from_cif(
    cif_path: str | Path,
    *,
    ion: str,
    import_cif_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Run PyCrystalField.importCIF and return point-charge Stevens parameters."""

    path = Path(cif_path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in {".cif", ".mcif"}:
        raise ValueError("CIF input must use a .cif or .mcif file.")

    cef = _import_pycrystalfield()
    output = _call_import_cif(
        cef,
        path,
        ion,
        dict(import_cif_kwargs or {}),
    )
    cflevels = _select_cflevels(output)
    parameters = extract_parameters(cflevels)

    metadata: dict[str, Any] = {
        "cif_path": str(path.resolve()),
        "pycrystalfield_object_type": type(cflevels).__name__,
        "pycrystalfield_parameter_labels": [
            str(x) for x in list(getattr(cflevels, "BnmLabels", []))
        ],
    }

    if hasattr(cflevels, "H"):
        H = np.asarray(cflevels.H)
        metadata["pycrystalfield_hamiltonian_shape"] = list(H.shape)
    if hasattr(cflevels, "J"):
        try:
            metadata["pycrystalfield_J"] = float(cflevels.J)
        except Exception:
            pass

    return parameters, metadata
