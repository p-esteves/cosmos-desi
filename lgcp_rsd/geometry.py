"""Survey geometry: cone footprint with angular holes and a radial selection function.

The observer sits at `observer` (3,), the survey axis is `axis` (unit 3-vector).
A point s is inside the footprint if
    r_min <= |s - observer| <= r_max,
    angle(s - observer, axis) <= theta_max,
    it is not inside any circular angular hole.
The radial selection sel(r) in [0, 1] thins both galaxies and randoms, so that
nbar(r) is proportional to sel(r) inside the footprint.
"""

from dataclasses import dataclass, field
import numpy as np
from scipy.interpolate import UnivariateSpline


@dataclass
class Survey:
    observer: np.ndarray
    axis: np.ndarray
    r_min: float
    r_max: float
    theta_max: float  # radians
    sel_center: float
    sel_width: float
    hole_dirs: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    hole_radii: np.ndarray = field(default_factory=lambda: np.zeros(0))

    # ------------------------------------------------------------------
    def sel(self, r):
        """Smooth radial selection (Gaussian bump), in [0, 1]."""
        return np.exp(-0.5 * ((r - self.sel_center) / self.sel_width) ** 2)

    def polar(self, s):
        d = s - self.observer[None, :]
        r = np.linalg.norm(d, axis=1)
        rhat = d / r[:, None]
        cos_t = np.clip(rhat @ self.axis, -1.0, 1.0)
        return r, rhat, np.arccos(cos_t)

    def in_holes(self, rhat):
        if len(self.hole_radii) == 0:
            return np.zeros(rhat.shape[0], dtype=bool)
        ang = np.arccos(np.clip(rhat @ self.hole_dirs.T, -1.0, 1.0))  # (N, H)
        return np.any(ang < self.hole_radii[None, :], axis=1)

    def in_footprint(self, s, include_holes=True):
        r, rhat, th = self.polar(s)
        ok = (r >= self.r_min) & (r <= self.r_max) & (th <= self.theta_max)
        if include_holes:
            ok &= ~self.in_holes(rhat)
        return ok

    def boundary_distance(self, s):
        """Comoving distance (Mpc/h) to the nearest footprint boundary (outer cone or hole edge).

        Returns (dist, in_hole). For points inside a hole, dist is the distance to the hole edge.
        """
        r, rhat, th = self.polar(s)
        d_rad = np.minimum(r - self.r_min, self.r_max - r)
        d_ang = r * np.sin(np.clip(self.theta_max - th, 0.0, None))
        dist = np.minimum(d_rad, d_ang)
        in_hole = self.in_holes(rhat)
        if len(self.hole_radii):
            ang = np.arccos(np.clip(rhat @ self.hole_dirs.T, -1.0, 1.0))
            d_hole = r[:, None] * np.sin(np.abs(ang - self.hole_radii[None, :]))
            dist = np.minimum(dist, d_hole.min(axis=1))
        return dist, in_hole

    # ------------------------------------------------------------------
    def _orthobasis(self):
        a = self.axis / np.linalg.norm(self.axis)
        tmp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(a, tmp)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        return a, e1, e2

    def sample_directions(self, n, rng, theta_max=None):
        tm = self.theta_max if theta_max is None else theta_max
        a, e1, e2 = self._orthobasis()
        cos_t = rng.uniform(np.cos(tm), 1.0, n)
        sin_t = np.sqrt(1.0 - cos_t ** 2)
        ph = rng.uniform(0.0, 2.0 * np.pi, n)
        return (cos_t[:, None] * a[None, :]
                + (sin_t * np.cos(ph))[:, None] * e1[None, :]
                + (sin_t * np.sin(ph))[:, None] * e2[None, :])

    def sample_uniform_cone(self, n, rng):
        """Points uniform in volume inside the cone shell (holes and selection NOT applied)."""
        u = rng.uniform(0.0, 1.0, n)
        r = (self.r_min ** 3 + u * (self.r_max ** 3 - self.r_min ** 3)) ** (1.0 / 3.0)
        return self.observer[None, :] + r[:, None] * self.sample_directions(n, rng)

    def make_randoms(self, n_target, rng):
        """Randoms with density proportional to nbar(r): uniform cone -> holes -> sel(r) thinning."""
        out = []
        n_have = 0
        while n_have < n_target:
            p = self.sample_uniform_cone(int(1.5 * (n_target - n_have)) + 1000, rng)
            p = p[self.in_footprint(p)]
            r = np.linalg.norm(p - self.observer[None, :], axis=1)
            p = p[rng.uniform(size=len(p)) < self.sel(r)]
            out.append(p)
            n_have += len(p)
        return np.concatenate(out)[:n_target]

    def volume(self):
        return 2.0 * np.pi * (1.0 - np.cos(self.theta_max)) / 3.0 * (self.r_max ** 3 - self.r_min ** 3)


def add_random_holes(survey, n_holes, radius_range_deg, rng):
    dirs = survey.sample_directions(n_holes, rng, theta_max=0.85 * survey.theta_max)
    radii = np.deg2rad(rng.uniform(*radius_range_deg, n_holes))
    survey.hole_dirs = dirs
    survey.hole_radii = radii
    return survey


def alpha_over_r(r_randoms, r_eval, nbins=30, smooth=None, weights=None):
    """alpha(r)/r with alpha = 2 + dln nbar / dln r, estimated from the randoms.

    nbar(r) is proportional to N_r(r) / (r^2 dr) because the angular footprint does not
    depend on r. A smoothing spline is fitted to ln nbar vs ln r on interior bins.
    """
    edges = np.linspace(r_randoms.min(), r_randoms.max(), nbins + 1)
    cnt, _ = np.histogram(r_randoms, edges, weights=weights)
    rc = 0.5 * (edges[1:] + edges[:-1])
    good = cnt > 10.0
    if weights is not None:
        # Ensure bin weights are positive; fall back to unweighted counts check if weights < 1
        cnt_raw, _ = np.histogram(r_randoms, edges)
        good = (cnt > 0.0) & (cnt_raw > 10)
    good[0] = good[-1] = False  # edge bins are biased by the hard cuts
    lnr = np.log(rc[good])
    lnn = np.log(cnt[good] / (rc[good] ** 2))
    w = np.sqrt(np.maximum(cnt[good], 1.0))
    spl = UnivariateSpline(lnr, lnn, w=w, k=3, s=smooth if smooth is not None else len(lnr))
    lre = np.log(np.clip(r_eval, r_randoms.min(), r_randoms.max()))
    dlnn = spl.derivative()(lre)
    return (2.0 + dlnn) / r_eval
