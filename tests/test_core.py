import numpy as np

from felectroncrossings import FElectronCrossings
from felectroncrossings.operators import real_stevens_operators


def test_operators_are_hermitian():
    operators = real_stevens_operators(2.5)
    for operator in operators.stevens.values():
        assert np.allclose(operator, operator.conj().T)


def test_cubic_cein3_zero_field_degeneracy():
    analysis = FElectronCrossings.from_stevens(
        symmetry="Oh",
        parameters={"B40": 1.0 / 30.0, "B44": 1.0 / 6.0},
        ion="Ce3+",
    )
    levels, degeneracies = analysis.zero_field_levels()
    assert len(levels) == 2
    assert degeneracies.tolist() == [2, 4]
    assert np.isclose(levels[0], 0.0)


def test_run_returns_spectrum_and_crossing_table():
    analysis = FElectronCrossings.from_stevens(
        symmetry="Oh",
        parameters={"B40": 1.0 / 30.0, "B44": 1.0 / 6.0},
        ion="Ce3+",
    )
    result = analysis.run(
        directions={"100": (1, 0, 0)},
        eb_max_mev=12.0,
        plot_points=601,
    )
    spectrum = result.spectra["100"]
    assert spectrum.eigenvalues_meV.shape == (601, 6)
    assert spectrum.polarization.shape == (601, 6)
    assert list(result.crossings.columns)[0] == "direction"
    assert len(result.crossings) >= 1
    primary = result.crossings.iloc[0]
    assert 5.0 < primary["field_energy_meV"] < 10.0


def test_forbidden_terms_are_projected():
    analysis = FElectronCrossings.from_stevens(
        symmetry="Oh",
        parameters={"B20": 2.0, "B40": 0.03, "B44": 0.15},
        ion="Ce3+",
    )
    assert analysis.raw_parameters["B20"] == 2.0
    assert analysis.parameters["B20"] == 0.0
    assert analysis.symmetry_warnings


def test_pycrystalfield_parameter_extraction_adapter():
    from felectroncrossings.pycrystalfield_io import extract_parameters

    class FakeCFLevels:
        BnmLabels = ["B_2^0", "B_4^0", "B_4^4"]
        B = np.array([0.12, 0.03, 0.15])

    parameters = extract_parameters(FakeCFLevels())
    assert parameters == {"B20": 0.12, "B40": 0.03, "B44": 0.15}
