# FElectronCrossings

`FElectronCrossings` analyzes field-induced crystal-electric-field (CEF) level
crossings. It accepts either:

1. Stevens coefficients plus a point-group symmetry, or
2. a crystallographic CIF file, an ion, and a symmetry. In the CIF workflow,
   PyCrystalField is used to estimate Stevens coefficients with its point-charge
   model.

The first release packages the validated **real Stevens-operator, effective-J**
workflow used in the source notebooks. It supports rank-2 and rank-4 coefficients
and is directly suitable for Ce\(^{3+}\), \(J=5/2\). The architecture allows
rank-6 support to be added later for ions with larger \(J\). Currently meant to work for the J = 5/2 class of rare earth elements.

## Installation

From this folder:

```bash
python -m pip install -e .
```

For CIF input, install PyCrystalField separately:

```bash
python -m pip install "git+https://github.com/asche1/PyCrystalField.git@master"
```

PyCrystalField's `importCIF` routine orients the local axes and builds a
point-charge CEF model. FElectronCrossings then extracts the coefficients,
checks them against the requested symmetry, and runs the same crossing analysis
used for direct Stevens input.

## Python API: Stevens parameters

```python
from felectroncrossings import FElectronCrossings

analysis = FElectronCrossings.from_stevens(
    symmetry="Oh",
    parameters={
        "B40": 0.0333333333,
        "B44": 0.1666666667,
    },
    ion="Ce3+",
)

result = analysis.run(
    directions={
        "100": (1, 0, 0),
        "110": (1, 1, 0),
        "111": (1, 1, 1),
    },
    eb_max_mev=20.0,
)

print(result.crossings)
fig, axes = analysis.plot_spectrum("100", result=result)
fig.savefig("CeIn3_100_spectrum.png", dpi=220, bbox_inches="tight")
result.save("CeIn3_results")
```

## Python API: CIF input through PyCrystalField

```python
from felectroncrossings import FElectronCrossings

analysis = FElectronCrossings.from_cif(
    "CeIn3.cif",
    ion="Ce3+",
    symmetry="Oh",
)

print(analysis.parameters)

result = analysis.run(
    directions={"100": (1, 0, 0), "111": (1, 1, 1)},
    eb_max_mev=20.0,
)
result.save("CeIn3_pycf_results")
```

Additional keyword arguments are forwarded to `PyCrystalField.importCIF`.

## Command line

Stevens coefficients:

```bash
felectron-crossings stevens \
  --symmetry Oh \
  --ion Ce3+ \
  --param B40=0.0333333333 \
  --param B44=0.1666666667 \
  --direction 100 \
  --direction 111 \
  --eb-max 20 \
  --output CeIn3_results
```

CIF input:

```bash
felectron-crossings cif CeIn3.cif \
  --symmetry Oh \
  --ion Ce3+ \
  --direction 100 \
  --direction 111 \
  --eb-max 20 \
  --output CeIn3_pycf_results
```

## Output

`analysis.run(...)` returns an `AnalysisResult` containing:

- `crossings`: a pandas table of accepted direct and avoided crossings.
- `spectra`: one `SpectrumResult` per requested direction.
- `parameters`: the symmetry-processed Stevens coefficients.
- `raw_parameters`: coefficients before symmetry projection.
- `metadata`: ion, \(J\), symmetry, field conversion, and source information.

`result.save(directory)` writes:

- `crossings.csv`
- `parameters.json`
- `metadata.json`
- one compressed spectrum `.npz` file per direction
- one eigenvalue-spectrum `.png` per direction

## Energy and magnetic-field convention

The field Hamiltonian is

\[
H(E_b)=H_\mathrm{CEF}-E_b J_{\hat n}.
\]

The horizontal scan variable \(E_b\) is in meV. When a Landé factor is known,

\[
E_b = g_J \mu_B B,
\]

so crossing fields are also reported in tesla. For Ce\(^{3+}\),
\(g_J=6/7\).

## Symmetry behavior

The symmetry layer:

- normalizes common Schoenflies aliases,
- reports coefficients forbidden by the requested symmetry,
- removes forbidden coefficients when `enforce_symmetry=True`,
- checks the cubic \(B_4^4=5B_4^0\) relation,
- preserves both raw and projected parameter dictionaries.

For low-symmetry groups, this alpha release uses real tesseral Stevens
coefficients only. Sine-type tesseral terms and arbitrary local-axis rotations
are future extensions.

## Scientific caution

CIF-derived PyCrystalField coefficients are point-charge estimates, not fitted
experimental CEF parameters. A structurally valid estimate can still predict
the wrong level ordering or inaccurate crossing fields. The package therefore
retains the raw PyCrystalField coefficients and all symmetry warnings in the
result metadata.
