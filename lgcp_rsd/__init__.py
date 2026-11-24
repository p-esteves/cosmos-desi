"""lgcp_rsd: unbinned (mesh-free) field-level inference of linear redshift-space distortions.

Modules
-------
cosmo       : linear P(k) (no-wiggle and full BAO wiggle), growth D(z), f(z), comoving geometry
geometry    : cone footprint, holes, radial selection, randoms, alpha(r)/r
basis       : Fourier basis in an embedding box, Kaiser design matrices, CIC/NGP mesh binning
mocks       : independent 2LPT + b2 + FoG forward model and Cox point-process sampler
model       : Rao-Blackwellized Slepian marginal likelihood, Laplace/NUTS, Wiener sampling, B1/B3
diagnostics : SBC ranks, Sailynoja ECDF bands, CRPS/log-score, r(k) and boundary coverage
desi        : preregistered DESI DR1 LRG NGC sub-volumes and weighted likelihood pipeline
"""

from . import basis, cosmo, desi, diagnostics, geometry, mocks, model

__all__ = ["basis", "cosmo", "desi", "diagnostics", "geometry", "mocks", "model"]
__version__ = "0.2.0"
