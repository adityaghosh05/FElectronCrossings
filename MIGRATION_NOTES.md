# Notebook-to-package migration

The package extracts the reusable analysis from the two source notebooks.

| Notebook responsibility | Package module |
|---|---|
| Angular-momentum and Stevens matrices | `operators.py` |
| Symmetry-specific coefficient selection | `symmetry.py` |
| CEF Hamiltonian construction | `hamiltonian.py` |
| Directional field scan | `crossings.py` |
| Candidate refinement and direct/avoided classification | `crossings.py` |
| Eigenvalue diagnostic plot | `plotting.py` |
| PyCrystalField/CIF coefficient extraction | `pycrystalfield_io.py` |
| User-facing workflow | `api.py` |
| Tables and saved outputs | `models.py` |

The notebook convention `H = H0 - Eb * Jn` is unchanged. The transition detector
also retains the two-source candidate search: minima of the ground-state gap and
peaks in the ground-state polarization derivative.
