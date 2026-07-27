from felectroncrossings import FElectronCrossings

analysis = FElectronCrossings.from_stevens(
    symmetry="Oh",
    ion="Ce3+",
    title="CeIn3",
    parameters={
        "B40": 0.0333333333,
        "B44": 0.1666666667,
    },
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
result.save("CeIn3_results")
