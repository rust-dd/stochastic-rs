"""Small constructors shared by copula and exported-name tests."""

import stochastic_rs as sr

BIVARIATE = {
    "Amh": (0.25,),
    "Bb1": (0.8, 1.4),
    "Bb7": (1.3, 0.9),
    "Clayton": (0.5,),
    "Fgm": (0.3,),
    "Frank": (2.0,),
    "Galambos": (1.5,),
    "GaussianCopula": (0.4,),
    "Gumbel": (1.4,),
    "HuslerReiss": (1.0,),
    "Independence": (),
    "Joe": (1.4,),
    "MarshallOlkin": (0.4, 0.7),
    "Plackett": (2.0,),
    "TCopula": (0.35, 6.0),
}


CORR = [[1.0, 0.4], [0.4, 1.0]]
MULTIVARIATE = {
    "GaussianMultivariate": lambda: sr.GaussianMultivariate(CORR),
    "TMultivariate": lambda: sr.TMultivariate(CORR, 5),
    "CVine": lambda: sr.CVine(2),
    "DVine": lambda: sr.DVine(2),
    "RVine": lambda: sr.RVine(2, structure="cvine"),
    "NestedArchimedean": lambda: sr.NestedArchimedean("clayton", sr.NacNode(0.5, [0, 1]), 2),
}
