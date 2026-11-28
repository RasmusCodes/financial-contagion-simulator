"""fcsim - financial contagion simulator.

Network mathematics (graphs, centrality, Markov chains, percolation), classical contagion models
(Eisenberg-Noe, Rogers-Veraart, Furfine, Gai-Kapadia, DebtRank, fire sales, cross-holdings, production
networks), credit-risk models, network reconstruction, and a multi-channel Monte Carlo stress engine.

Every core algorithm is written with NumPy/SciPy primitives and tested against a production library
(networkx, scipy.optimize, scipy.linalg) and against synthetic cases with known answers.
"""
from ._version import MODEL_VERSION, __version__

__all__ = ["__version__", "MODEL_VERSION"]
