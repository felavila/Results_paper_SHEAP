"""Synthetic AGN spectra for SHEAP uncertainty-coverage experiments.

The four rest-frame windows and nominal pixel counts are from the submitted
SHEAP manuscript. The default analytic models are illustrative, not exact
reproductions of the paper's stellar/iron/Balmer templates. For formal
within-model coverage, use reference_from_model() or reference_from_flux()
with the actual SHEAP model and its fixed physical parameter vector.

Dependencies: numpy (matplotlib is optional for plotting).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import numpy as np

C_KMS = 299792.458
FWHM_TO_SIGMA = 2 * np.sqrt(2 * np.log(2))

# Section 3, Table 1 and Table D.1 of the manuscript.
# Pixel counts are nominal defaults; the real wavelength grids can be supplied.
PAPER_MODELS = {
    "CIV": {
        "sample": "Wu & Shen (2022)",
        "limits": (1100., 2750.), "n_pixels": 3809, "pivot": 1350.,
        "n_broad": 3, "n_narrow": 0, "n_outflow": 0,
        "fe": False, "balmer": False, "host": False,
    },
    "MgII": {
        "sample": "Pan et al. (2025)",
        "limits": (1750., 4400.), "n_pixels": 7781, "pivot": 3000.,
        "n_broad": 1, "n_narrow": 0, "n_outflow": 0,
        "fe": True, "balmer": True, "host": False,
    },
    "Hbeta_MgII": {
        "sample": "Sanchez-Saez et al. (2018)",
        "limits": (2450., 5500.), "n_pixels": 3808, "pivot": 5100.,
        "n_broad": 2, "n_narrow": 1, "n_outflow": 1,
        "fe": True, "balmer": True, "host": True,
    },
    "Halpha": {
        "sample": "Bernal et al.",
        "limits": (3800., 8000.), "n_pixels": 2878, "pivot": 5100.,
        "n_broad": 2, "n_narrow": 1, "n_outflow": 0,
        "fe": True, "balmer": True, "host": True,
    },
}


def wavelength_grid(region, n_pixels=None, logarithmic=False):
    cfg = PAPER_MODELS[region]
    lo, hi = cfg["limits"]
    n = cfg["n_pixels"] if n_pixels is None else int(n_pixels)
    if n < 2:
        raise ValueError("n_pixels must be >= 2.")
    return np.geomspace(lo, hi, n) if logarithmic else np.linspace(lo, hi, n)


def gaussian_line(wave, center, fwhm_kms, integrated_flux, vshift_kms=0.):
    """Gaussian flux density, parameterized by integrated flux and FWHM."""
    if center <= 0 or fwhm_kms <= 0:
        raise ValueError("Line center and FWHM must be positive.")
    center_shifted = center * (1 + vshift_kms / C_KMS)
    sigma = center * fwhm_kms / (C_KMS * FWHM_TO_SIGMA)
    return integrated_flux / (np.sqrt(2 * np.pi) * sigma) * np.exp(
        -0.5 * ((np.asarray(wave) - center_shifted) / sigma)**2
    )


def powerlaw(wave, amplitude=1., pivot=5100., alpha=-1.5):
    return amplitude * (np.asarray(wave) / pivot)**alpha


# Rest wavelengths from Table D.1. EWs below are illustrative assumptions,
# relative to the injected AGN power law at each line center (Angstrom).
_BROAD_UV = [
    ("Lyalpha", 1215.670, 80.), ("NV", 1240.812, 12.),
    ("OI_SiII", 1304.350, 5.), ("SiIV", 1393.755, 7.),
    ("OIV]", 1402.770, 6.), ("CIV", 1549.479, 45.),
    ("HeII1640", 1640.420, 5.), ("AlIII", 1858.753, 4.),
    ("SiIII]", 1892., 6.), ("CIII]", 1908.730, 18.),
    ("HeII2733", 2733.290, 1.),
]
_BROAD_MG = [
    ("AlIII", 1858.753, 4.), ("SiIII]", 1892., 6.),
    ("CIII]", 1908.730, 18.), ("HeII2733", 2733.290, 1.),
    ("MgII", 2799., 35.), ("HeI2945", 2945.106, 1.),
    ("HeI3188", 3187.745, 1.), ("HeII3203", 3203.100, 1.),
    ("Hepsilon", 3970.072, 4.), ("Hdelta", 4101.742, 7.),
    ("Hgamma", 4340.471, 14.), ("Hbeta", 4861.333, 45.),
]
_BROAD_OPT = [
    ("Hepsilon", 3970.072, 4.), ("Hdelta", 4101.742, 7.),
    ("HeI4144", 4143.761, 1.), ("Hgamma", 4340.471, 14.),
    ("HeI4471", 4471.479, 2.), ("HeII4686", 4685.710, 4.),
    ("Hbeta", 4861.333, 45.), ("HeI5877", 5877.254, 3.),
    ("OI6046", 6046.440, 1.), ("Halpha", 6562.820, 150.),
    ("OI7002", 7002.230, 1.), ("HeI7065", 7065.196, 2.),
    ("OI7258", 7258.246, 0.5), ("HeI7281", 7281.349, 0.5),
    ("OI7774", 7774.170, 1.), ("HeI7816", 7816.136, 0.5),
]
_NARROW_COMMON = [
    ("NeIII3869", 3868.760, 5.), ("Hepsilon", 3970.072, 1.),
    ("Hdelta", 4101.742, 1.5), ("HeI4144", 4143.761, 0.5),
    ("Hgamma", 4340.471, 3.), ("OIII4363", 4363.214, 1.),
    ("HeI4471", 4471.479, 0.5), ("HeII4686", 4685.710, 2.),
    ("Hbeta", 4861.333, 8.), ("OIII5007", 5006.803, 35.),
    ("OIII4959", 4958.896, 0.),  # integrated flux tied to OIII5007
]
_NARROW_UV = [
    ("HeII2733", 2733.290, 0.4), ("HeI2945", 2945.106, 0.5),
    ("HeI3188", 3187.745, 0.5), ("HeII3203", 3203.100, 0.5),
    ("NeV3347", 3346.790, 1.), ("NeV3426", 3426.850, 3.),
    ("OII3728", 3728., 5.),
]
_NARROW_RED = [
    ("HeI5877", 5877.254, 1.), ("OI6300", 6300.304, 3.),
    ("OI6364", 6363.776, 1.), ("NII6583", 6583.460, 15.),
    ("NII6548", 6548.050, 0.), ("Halpha", 6562.820, 24.),
    ("SII6716", 6716.440, 6.), ("SII6731", 6730.810, 5.),
    ("HeI7065", 7065.196, 0.5), ("HeI7281", 7281.349, 0.3),
]

# Width and integrated-flux proportions of each broad Gaussian.
_BROAD_SHAPES = {
    1: ((4000.,), (1.,)),
    2: ((2500., 5500.), (0.55, 0.45)),
    3: ((2500., 5000., 8500.), (0.25, 0.55, 0.20)),
}


def combined_fwhm(widths, fractions):
    """FWHM in km/s of a centered, co-centred sum of Gaussians."""
    widths = np.asarray(widths, dtype=float)
    fracs = np.asarray(fractions, dtype=float)
    sigmas = widths / FWHM_TO_SIGMA
    def profile(v):
        return np.sum(fracs / sigmas * np.exp(-0.5 * (v / sigmas)**2))
    target = profile(0.) / 2
    lo, hi = 0., 5 * np.max(widths)
    for _ in range(64):
        mid = (lo + hi) / 2
        if profile(mid) > target:
            lo = mid
        else:
            hi = mid
    return float(lo + hi)


@dataclass
class ReferenceSpectrum:
    region: str
    wavelength: np.ndarray
    flux_true: np.ndarray
    continuum: np.ndarray | None
    components: dict
    truth: dict
    source: str


def _toy_fe(wave, agn, pivot):
    # Broad positive blends for demonstration only, NOT empirical Fe templates.
    features = [(2250, 85, .10), (2400, 100, .16), (2600, 95, .15),
                (2850, 70, .10), (3150, 150, .045), (4450, 95, .09),
                (4570, 55, .13), (5200, 100, .07), (5350, 80, .04)]
    return agn * sum(a * np.exp(-0.5 * ((wave - c) / s)**2)
                     for c, s, a in features)


def _toy_balmer(wave, agn, pivot):
    # Smooth blueward continuum plus broad high-order Balmer lines.
    edge = 3646.
    blue = .16 * powerlaw(wave, 1., edge, 2.) * (wave < edge)
    component = agn * blue
    for n in range(8, 21):
        center = edge / (1 - 4 / n**2)
        area = np.interp(center, wave, agn) * 1.8 * (8 / n)**2
        component += gaussian_line(wave, center, 2500., area)
    return component


def _toy_host(wave, agn_pivot, pivot, fraction):
    # Red continuum with a simplified 4000-A break and absorption features.
    # Not a stellar-population template or a model of stellar kinematics.
    shape = (wave / pivot)**0.8 * (1 - .26 / (1 + np.exp((wave - 4000.) / 35.)))
    for center, depth, sigma in [(3933.7, .18, 4.), (3968.5, .12, 4.),
                                 (4304., .09, 8.), (5175., .10, 5.),
                                 (5892., .08, 4.)]:
        shape *= 1 - depth * np.exp(-0.5 * ((wave - center) / sigma)**2)
    ref = np.interp(pivot, wave, shape)
    return agn_pivot * fraction / (1 - fraction) * shape / ref


def _check_wave(wave):
    w = np.asarray(wave, dtype=float)
    if w.ndim != 1 or w.size < 2 or not np.all(np.isfinite(w)):
        raise ValueError("wavelength must be a finite 1D array.")
    if np.any(np.diff(w) <= 0):
        raise ValueError("wavelength must be strictly increasing.")
    return w


def _on_grid(value, wave, name):
    v = np.asarray(value, dtype=float)
    if v.shape != wave.shape or not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be finite and match wavelength shape.")
    return v


def build_model(region, wavelength=None, amplitude=1., alpha=-1.5,
                host_fraction=None, components_override=None):
    """Build an illustrative reference model in one of the paper's windows.

    components_override: optional mapping of 'fe', 'balmer', 'host' to arrays
    already evaluated on the same wavelength grid, in the same f_lambda units.
    Only replace enabled components. Real SHEAP models should instead be
    passed to reference_from_model() to preserve exact parameterization.
    """
    cfg = PAPER_MODELS[region]
    wave = _check_wave(wavelength_grid(region) if wavelength is None else wavelength)
    if not (wave[0] <= cfg["pivot"] <= wave[-1]):
        raise ValueError("Input wavelength grid must include the reference pivot.")
    if amplitude <= 0 or not np.isfinite(amplitude) or not np.isfinite(alpha):
        raise ValueError("amplitude must be positive and alpha finite.")
    agn = powerlaw(wave, amplitude, cfg["pivot"], alpha)
    agn_at = lambda lam: amplitude * (lam / cfg["pivot"])**alpha
    comp = {"agn": agn, "broad": np.zeros_like(wave),
            "narrow": np.zeros_like(wave), "outflow": np.zeros_like(wave),
            "fe": np.zeros_like(wave), "balmer": np.zeros_like(wave),
            "host": np.zeros_like(wave)}
    lines = {}
    widths, fractions = _BROAD_SHAPES[cfg["n_broad"]]
    broad = {
        "CIV": _BROAD_UV, "MgII": _BROAD_MG,
        "Hbeta_MgII": _BROAD_MG + [x for x in _BROAD_OPT
                                    if x[0] in ("HeI4144", "HeI4471", "HeII4686")],
        "Halpha": _BROAD_OPT,
    }[region]
    for name, lam, ew in broad:
        # Only inject transitions within the model's intended wavelength range.
        if not (wave[0] <= lam <= wave[-1]):
            continue
        area = float(agn_at(lam) * ew)
        for width, fraction in zip(widths, fractions):
            comp["broad"] += gaussian_line(wave, lam, width, area * fraction)
        lines[f"{name}_broad"] = {
            "center": lam, "flux": area, "fwhm_kms": combined_fwhm(widths, fractions),
            "ew_agn": ew, "component_fwhm_kms": list(widths),
            "component_flux": [area * f for f in fractions],
        }

    if cfg["n_narrow"]:
        narrow = _NARROW_COMMON + (_NARROW_UV if region == "Hbeta_MgII" else _NARROW_RED)
        areas = {name: float(agn_at(lam) * ew) for name, lam, ew in narrow}
        areas["OIII4959"] = .3 * areas["OIII5007"]
        if "NII6583" in areas:
            areas["NII6548"] = .3 * areas["NII6583"]
        for name, lam, _ in narrow:
            if not (wave[0] <= lam <= wave[-1]):
                continue
            area = areas[name]
            comp["narrow"] += gaussian_line(wave, lam, 350., area)
            lines[f"{name}_narrow"] = {"center": lam, "flux": area, "fwhm_kms": 350.}
            if cfg["n_outflow"] and name in ("NeV3347", "NeV3426", "OII3728",
                                               "NeIII3869", "OIII4959", "OIII5007"):
                out_area = .30 * area
                comp["outflow"] += gaussian_line(wave, lam, 900., out_area, -250.)
                lines[f"{name}_outflow"] = {
                    "center": lam, "flux": out_area, "fwhm_kms": 900.,
                    "vshift_kms": -250.,
                }

    if cfg["fe"]:
        comp["fe"] = _toy_fe(wave, agn, cfg["pivot"])
    if cfg["balmer"]:
        comp["balmer"] = _toy_balmer(wave, agn, cfg["pivot"])
    if cfg["host"]:
        frac = (.35 if region == "Hbeta_MgII" else .60) if host_fraction is None else host_fraction
        if not 0 <= frac < 1:
            raise ValueError("host_fraction must be in [0,1).")
        comp["host"] = _toy_host(wave, amplitude, cfg["pivot"], frac)
    for name, arr in (components_override or {}).items():
        if name not in ("fe", "balmer", "host") or not cfg[name]:
            raise ValueError(f"Component {name!r} is not enabled for this model.")
        comp[name] = _on_grid(arr, wave, name)

    continuum = comp["agn"] + comp["host"] + comp["fe"] + comp["balmer"]
    flux_true = sum(comp.values())
    truth = {
        "alpha": float(alpha), "agn_amplitude_at_pivot": float(amplitude),
        "pivot_A": cfg["pivot"], "lines": lines,
        "host_fraction_agn_plus_host_at_pivot": float(
            np.interp(cfg["pivot"], wave, comp["host"]) /
            np.interp(cfg["pivot"], wave, comp["agn"] + comp["host"])
        ),
        "units": "input flux-density units; line flux is flux density times Angstrom",
    }
    return ReferenceSpectrum(region, wave, flux_true, continuum, comp, truth,
                             "illustrative_analytic_model")


def reference_from_flux(region, wavelength, flux_true, continuum=None,
                        truth=None, components=None):
    """Use a noiseless reference already evaluated with the exact SHEAP model.

    flux_true, continuum, and observational errors must have consistent units.
    Do not supply noisy observed flux as the noise-free reference.
    """
    if region not in PAPER_MODELS:
        raise KeyError(region)
    wave = _check_wave(wavelength)
    flux = _on_grid(flux_true, wave, "flux_true")
    cont = None if continuum is None else _on_grid(continuum, wave, "continuum")
    parts = {key: _on_grid(val, wave, key) for key, val in (components or {}).items()}
    return ReferenceSpectrum(region, wave, flux, cont, parts,
                             dict(truth or {}), "user_supplied_noiseless_model")


def reference_from_model(region, wavelength, params_true, evaluate,
                         continuum=None, truth=None, components=None):
    """Adapt any SHEAP version by providing evaluate(wavelength, params_true).

    evaluate must return a single noiseless 1D total model in physical (or
    consistently normalized) flux units. Supply the fitted/native parameter
    vector in its correct coordinate system and preserve it as the truth.
    """
    wave = _check_wave(wavelength)
    params = np.asarray(params_true)
    if params.ndim != 1 or not np.all(np.isfinite(params)):
        raise ValueError("params_true must be one finite 1D parameter vector.")
    flux = np.asarray(evaluate(wave, params), dtype=float)
    metadata = dict(truth or {})
    metadata["params_true"] = params.tolist()
    return reference_from_flux(region, wave, flux, continuum, metadata, components)


@dataclass
class SimulationBatch:
    region: str
    spectra: np.ndarray  # (N, 3, L): wavelength, noisy flux density, sigma
    valid_mask: np.ndarray  # (N, L): True iff pixel is valid
    flux_true: np.ndarray
    snr_target: float | None
    snr_expected: float
    snr_definition: str
    truth: dict
    source: str
    continuum: np.ndarray | None = None

    def save(self, path):
        """Portable compressed NPZ, with truth as JSON (no pickle needed)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, region=self.region, spectra=self.spectra,
            valid_mask=self.valid_mask, flux_true=self.flux_true,
            continuum=np.array([]) if self.continuum is None else self.continuum,
            snr_target=np.nan if self.snr_target is None else self.snr_target,
            snr_expected=self.snr_expected, snr_definition=self.snr_definition,
            truth_json=json.dumps(self.truth, default=lambda x: np.asarray(x).tolist()),
            source=self.source,
        )


def simulate_spectra(reference, n_observations=200, snr=20., sigma_template=None,
                     valid_mask=None, snr_mask=None, snr_basis="continuum",
                     seed=42, dtype=np.float64):
    """Generate independent noisy observations of a fixed reference spectrum.

    The noise is zero-mean independent Gaussian noise with pixel-specific sigma.
    If sigma_template is supplied, its wavelength dependence is preserved.
    If snr is None, its absolute values are preserved; otherwise it is rescaled
    so the mean reference signal / sigma is snr over valid snr_mask pixels.
    SNR uses the continuum when snr_basis='continuum', or total noiseless flux
    when snr_basis='total'. The definition is not implicitly the SDSS DR16 one.

    False valid_mask pixels and invalid/nonpositive sigma_template entries are
    returned with finite reference flux and sigma=inf, as well as an explicit
    mask. Pass valid_mask to the fitter using the appropriate SHEAP API.
    """
    if int(n_observations) != n_observations or n_observations < 1:
        raise ValueError("n_observations must be a positive integer.")
    n = int(n_observations)
    wave = reference.wavelength
    flux = reference.flux_true
    l = wave.size
    if not np.issubdtype(np.dtype(dtype), np.floating):
        raise ValueError("dtype must be floating point.")
    if snr_basis == "continuum":
        if reference.continuum is None:
            raise ValueError("Supply a continuum or use snr_basis='total'.")
        signal = reference.continuum
    elif snr_basis == "total":
        signal = flux
    else:
        raise ValueError("snr_basis must be 'continuum' or 'total'.")
    if sigma_template is None:
        if snr is None:
            raise ValueError("snr=None requires sigma_template in absolute units.")
        # Flat Gaussian noise by default, in the same units as the reference.
        sigma = np.ones(l) * np.median(np.abs(signal))
    else:
        sigma = np.array(sigma_template, dtype=float, copy=True)
    if sigma.shape != (l,):
        raise ValueError("sigma_template must be a 1D array matching wavelength.")

    valid = np.isfinite(sigma) & (sigma > 0)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != (l,):
            raise ValueError("valid_mask must be a 1D boolean array.")
        valid &= mask
    use_snr = valid.copy()
    if snr_mask is not None:
        sm = np.asarray(snr_mask, dtype=bool)
        if sm.shape != (l,):
            raise ValueError("snr_mask must be a 1D boolean array.")
        use_snr &= sm
    if not np.any(use_snr):
        raise ValueError("No valid pixels for S/N calculation.")
    current_snr = float(np.mean(signal[use_snr] / sigma[use_snr]))
    if not np.isfinite(current_snr) or current_snr <= 0:
        raise ValueError("Reference mean S/N must be positive and finite.")
    if snr is not None:
        if not np.isfinite(snr) or snr <= 0:
            raise ValueError("snr must be positive and finite.")
        sigma[valid] *= current_snr / snr
    expected = float(np.mean(signal[use_snr] / sigma[use_snr]))

    rng = np.random.default_rng(seed)
    spec = np.empty((n, 3, l), dtype=dtype)
    spec[:, 0, :] = wave
    spec[:, 1, :] = flux
    spec[:, 1, valid] += rng.normal(size=(n, np.sum(valid))) * sigma[valid]
    sigma[~valid] = np.inf
    spec[:, 2, :] = sigma

    return SimulationBatch(reference.region, spec,
                           np.broadcast_to(valid, (n, l)).copy(),
                           flux.copy(), None if snr is None else float(snr),
                           expected, f"mean noiseless {snr_basis}/sigma over selected valid pixels",
                           reference.truth, reference.source, reference.continuum)


def simulate_grid(references, snr_levels=(5, 10, 20, 50, 100),
                  n_observations=200, seed=42, settings=None, dtype=np.float64):
    """Yield one (region, snr, SimulationBatch) at a time to limit RAM use.

    settings: optional mapping region -> keyword options for simulate_spectra
    (e.g., sigma_template, snr_mask, valid_mask, snr_basis).
    Independent random streams are used for each region/SNR combination.
    """
    snr_levels = list(snr_levels)
    streams = iter(np.random.SeedSequence(seed).spawn(len(references) * len(snr_levels)))
    for region, ref in references.items():
        for snr in snr_levels:
            yield region, snr, simulate_spectra(
                ref, n_observations=n_observations, snr=snr, seed=next(streams),
                dtype=dtype, **(settings or {}).get(region, {}),
            )


def plot_example(reference, batch, observation=0, ax=None):
    """Optional visual inspection, using Matplotlib."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 3))
    w = reference.wavelength
    valid = batch.valid_mask[observation]
    ax.plot(w[valid], batch.spectra[observation, 1, valid], color=".55",
            lw=.7, label="Simulated observation")
    ax.plot(w, reference.flux_true, color="black", lw=1.2, label="True model")
    if reference.continuum is not None:
        ax.plot(w, reference.continuum, color="tab:orange", lw=1, label="Continuum")
    ax.set(xlabel=r"Rest wavelength (Å)", ylabel="Flux density",
           title=f"{reference.region}: target S/N={batch.snr_target}")
    ax.legend(frameon=False)
    return ax


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("synthetic_sheap"))
    p.add_argument("--n-observations", type=int, default=200)
    p.add_argument("--snr", type=float, nargs="+", default=[5, 10, 20, 50, 100])
    p.add_argument("--regions", nargs="+", choices=PAPER_MODELS, default=list(PAPER_MODELS))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    refs = {key: build_model(key) for key in args.regions}
    for region, snr, batch in simulate_grid(
        refs, args.snr, args.n_observations, args.seed, dtype=np.float32
    ):
        out = args.output / f"{region}_snr{snr:g}.npz"
        batch.save(out)
        print(f"{out}: shape={batch.spectra.shape}, expected S/N={batch.snr_expected:.3f}")


if __name__ == "__main__":
    main()
