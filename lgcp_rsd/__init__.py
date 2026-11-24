"""lgcp_rsd: unbinned (mesh-free) field-level inference of linear redshift-space distortions.

Modules
-------
cosmo     : linear P(k), growth D(z), f(z)
geometry  : cone footprint, holes, radial selection, randoms, alpha(r)/r
basis     : Fourier basis in an embedding box, Kaiser design matrices, mesh binning (baseline B2)
mocks     : independent 2LPT + b2 + FoG forward model for validation
model     : LGCP point-process likelihood (NumPyro), MAP and NUTS helpers
"""

__version__ = "0.1.0"
