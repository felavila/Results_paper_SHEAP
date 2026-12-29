"""Convert SHEAP jax_0.11 initial Gaussian models for runtime benchmarks.

No SHEAP, JAX, lmfit, pPXF or astropy imports are required to inspect a model.
Optional dependencies are imported only when their adapters are used.
All input wavelengths must be in the same rest-frame air/vacuum convention as
the SHEAP model, and flux/error must be in the units of SHEAP's initial amplitudes.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import warnings
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

C_KMS = 299792.458
FWHM_TO_SIGMA = 1 / np.sqrt(8 * np.log(2))


class ConversionError(ValueError):
    """The model cannot be represented faithfully by the requested adapter."""


@dataclass(frozen=True)
class Ref:
    """A raw SHEAP parameter expressed as a * root + b."""
    root: int
    a: float = 1.0
    b: float = 0.0

    def value(self, p):
        return self.a * p[self.root] + self.b

    def bounds(self, bounds):
        if self.a == 0:
            return self.b, self.b
        lo, hi = bounds[self.root]
        return tuple(sorted((self.a * lo + self.b, self.a * hi + self.b)))

    def scaled(self, a, b=0.0):
        return Ref(self.root, a * self.a, a * self.b + b)


@dataclass(frozen=True)
class GaussianLine:
    name: str
    wavelength: float
    region: str
    component: str
    amplitude: Ref
    shift: Ref
    width: Ref
    coordinate: str = "loglambda"


@dataclass
class Profile:
    name: str
    function: Any
    indices: np.ndarray
    line: Any
    kind: str


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _safe_name(name):
    return re.sub(r"[^a-zA-Z0-9_]", "_", str(name)).strip("_") or "line"


def _as_array(x):
    return np.asarray(x, dtype=float)


def get_sheap_fit(sheap, index=0):
    """Expose a fitted Sheapectral spectrum in the converter result format.

    The native model and observations use the original flux units; divide by
    the saved per-spectrum scale for comparison with the normalized adapters.
    Batch timing is retained separately rather than assigned to one object.
    """
    result = _get(sheap, "result")
    if result is None or not callable(_get(sheap, "spectral_model")):
        raise ConversionError("Run the SHEAP fit before calling get_sheap_fit.")
    spectra = _get(_get(sheap, "fitting_class"), "spec")
    if spectra is None:
        spectra = sheap.spectra
    w, y, e = _as_array(spectra[index])
    scale = float(result.scale[index])
    if not np.isfinite(scale) or scale <= 0.:
        raise ConversionError("Invalid SHEAP flux normalization.")
    model = _as_array(sheap.spectral_model(spectra[index, 0, :], result.params[index]))/scale
    y, e = y/scale, e/scale
    good = ~np.asarray(result.mask[index], dtype=bool)
    if not w.shape == model.shape == good.shape:
        raise ConversionError("SHEAP fit, spectrum and mask are not aligned.")
    good &= np.isfinite(w) & np.isfinite(y) & np.isfinite(e) & np.isfinite(model) & (e>0)
    elapsed = _get(result, "elapsed_time")
    seconds = None
    if len(result.params)==1 and isinstance(elapsed,(int,float,np.number)) and np.isfinite(elapsed):
        seconds = float(elapsed)
    return dict(wave=w, flux=y, error=e, model=model, goodpixels=good,
                seconds=seconds, elapsed_time=elapsed,
                chi2_red=float(result.chi2_red[index]))


class SheapModelConverter:
    """Translate a *single* initial SHEAP model, never the best-fitting parameters.

    Prefer from_sheap(sheap) with a Sheapectral instance after makemodel().
    This also makes the normalized data available via get_spectrum(index).
    Alternatively use from_fitter(fitter, wave_range=..., stage="step1")
    or from_result(result, wave_range=...) with a SheapResult.
    A bare SheapModel is accepted only if initial_params, constraints and
    dependencies are explicitly supplied, since it may contain fitted values.

    Supported emission lines: Gaussian SPAF in log(lambda), plus classical
    wavelength Gaussians for the SciPy/native evaluator. External adapters
    reject classical Gaussians rather than treating them as exactly equivalent.

    Fitting methods accept either index=<spectrum index> for from_sheap()
    or explicit wave, flux, error arrays. Index-only calls fit the available
    continuum and template components as well as lines by default.
    No extinction, redshift, wavelength-system or flux-density correction is
    repeated. SHEAP's original fitting normalization and pixel mask are reused.
    """

    def __init__(
        self, model, *, initial_params, constraints, dependencies,
        wave_range, profile_functions=None, profile_params_index_list=None,
        profile_names=None, spectral_lines=None, params_dict=None,
        ignore_unsupported=False, c_kms=C_KMS,
    ):
        self.model = model
        self.initial_params = _as_array(initial_params).copy()
        self.bounds = _as_array(constraints).copy()
        self.wave_range = tuple(map(float, wave_range))
        self.c_kms = float(c_kms)
        self.params_dict = params_dict if params_dict is not None else _get(model, "params_dict", {})
        if self.initial_params.ndim != 1 or self.bounds.shape != (len(self.initial_params), 2):
            raise ConversionError("Expected one initial parameter vector (P,) and constraints (P,2).")
        if len(self.wave_range) != 2 or not 0 < self.wave_range[0] < self.wave_range[1]:
            raise ConversionError("wave_range must be an increasing positive rest-frame range.")
        if not np.isfinite(self.initial_params).all() or np.isnan(self.bounds).any():
            raise ConversionError("Nonfinite initial values or NaN bounds.")
        if np.any(self.bounds[:, 0] > self.bounds[:, 1]):
            raise ConversionError("Reversed parameter bounds.")
        self.dependencies = list(dependencies) if dependencies is not None else []
        self.refs = self._resolve_dependencies()
        funcs = list(profile_functions if profile_functions is not None else _get(model, "profile_functions", []))
        inds = list(profile_params_index_list if profile_params_index_list is not None else _get(model, "profile_params_index_list", []))
        names = list(profile_names if profile_names is not None else (_get(model, "profile_names", []) or []))
        lines = list(spectral_lines if spectral_lines is not None else _get(model, "lines", []))
        if not funcs or len(funcs) != len(inds):
            raise ConversionError("Missing or mismatched profile functions / parameter-index lists.")
        if len(lines) != len(funcs):
            raise ConversionError("Expected one SpectralLine per profile. Supply spectral_lines in fitter profile order.")
        if names and len(names) != len(funcs):
            raise ConversionError("profile_names must have one entry per profile.")
        self.profiles, self.lines, self.skipped = [], [], []
        for i, (fn, idx, line) in enumerate(zip(funcs, inds, lines)):
            idx = np.asarray(idx, dtype=int).ravel()
            if len(idx) == 0 or np.any(idx < 0) or np.any(idx >= len(self.initial_params)):
                raise ConversionError(f"Invalid parameter indices for profile {i}: {idx}")
            name = str(getattr(fn, "profile_name", None) or (names[i] if names else _get(line, "profile", "")))
            lower = name.lower()
            ltext = " ".join(str(_get(line, k, "")) for k in ("line_name", "region", "profile")).lower()
            if ("gaussian" in (lower + " " + str(_get(line,"subprofile","")).lower())
                and hasattr(fn, "amplitude_rules") and hasattr(fn, "centers")):
                self._extract_spaf(fn, idx, line, i)
                kind = "line"
            elif lower in ("gaussian", "gaussian_loglambda", "gaussian_loglam"):
                self._extract_single(fn, idx, line, i)
                kind = "line"
            elif lower in ("balmer_cont", "balmercontinuum", "balmer_continuum") or "balmercontinuum" in ltext:
                kind = "balmer_cont"
            elif lower in ("balhiord", "balmerhighorder", "balmer_highorder") or "balmerhighorder" in ltext:
                kind = "balmer_highorder"
            elif lower in ("host", "hostmiles", "hostgalaxy") or "hostmiles" in ltext:
                kind = "host"
            elif lower == "bal" or any(s in lower + " " + ltext for s in ("bal_", "bal1", "absorption", "lorentz", "voigt", "tophat", "gsum")):
                kind = "unsupported"
            elif any(s in lower + " " + ltext for s in ("feii", "fe_ii", "fe ii", "fe iii", "feiii", "iron", "fe_template", "fe_uv", "fe_opt", "feuv", "feop", "feopt", "fe_complex", "feoptical", "feultraviolet")):
                kind = "feii"
            elif any(s in lower + " " + ltext for s in ("powerlaw", "power_law", "continuum", "polynomial", "linear")):
                kind = "continuum"
            else:
                kind = "unsupported"
            if kind == "unsupported":
                self.skipped.append(name)
                if not ignore_unsupported:
                    raise ConversionError(f"Unsupported profile {name!r}. Remove it or explicitly set ignore_unsupported=True.")
                continue
            self.profiles.append(Profile(name, fn, idx, line, kind))
        if not self.lines:
            raise ConversionError("No supported Gaussian emission lines found.")
        if self.skipped:
            warnings.warn(f"Explicitly excluded profiles: {self.skipped}", stacklevel=2)
        self._validate_initial()

    @classmethod
    def from_fitter(cls, fitter, *, wave_range, stage="step1", **kwargs):
        """Read the *unfitted* SheapModelFitting objects from jax_0.11.

        Dependencies are constructed from the selected fitting stage, not from
        fitter.dependencies, which may still be empty before fitter.__call__.
        """
        routine = _get(fitter, "fitting_routine", {}) or {}
        if routine and stage not in routine:
            raise ConversionError(f"Absent stage {stage!r}; available: {list(routine)}")
        step = routine.get(stage, {}) or {}
        tied = step.get("tied", None)
        if tied is not None and len(tied):
            from sheap.Assistants.parser_mapper import parse_dependencies
            deps = parse_dependencies(fitter._build_tied(tied))
        else:
            deps = []
        obj = cls(
            fitter.sheapmodel, initial_params=fitter.initial_params,
            constraints=fitter.constraints, dependencies=deps,
            wave_range=wave_range, profile_functions=fitter.profile_functions,
            profile_params_index_list=fitter.profile_params_index_list,
            profile_names=_get(fitter, "profile_names"),
            spectral_lines=_get(fitter, "region_list", _get(fitter.sheapmodel, "lines")),
            params_dict=_get(fitter, "params_dict"), **kwargs,
        )
        obj.stage = stage
        return obj

    @classmethod
    def from_result(cls, result, *, wave_range, stage=None, **kwargs):
        """Use the saved initial parameters, never the optimized result.params.

        stage=None uses the saved (normally final-stage) dependencies.
        To reconstruct a particular stage, specify e.g. stage="step1".
        """
        deps = result.dependencies
        if stage is not None:
            routine = _get(result, "fitting_routine", {}) or {}
            if stage not in routine:
                raise ConversionError(f"Absent stage {stage!r}; available: {list(routine)}")
            tied = routine[stage].get("tied", [])
            if tied is not None and len(tied):
                from sheap.Assistants.parser_mapper import (
                    make_get_param_coord_value, build_tied, parse_dependencies,
                )
                lookup = make_get_param_coord_value(result.params_dict, result.initial_params)
                deps = parse_dependencies(build_tied(tied, lookup))
            else:
                deps = []
        model = _get(result, "sheapmodel")
        if model is None:
            model = result
        # SheapResult explicitly stores these attributes, including when a
        # Sheapectral object was reconstructed from pickle.
        for key, value in {
            "profile_functions": _get(result, "profile_functions"),
            "profile_params_index_list": _get(result, "profile_params_index_list"),
            "profile_names": _get(result, "profile_names"),
            "spectral_lines": _get(result, "region_list"),
            "params_dict": _get(result, "params_dict"),
        }.items():
            if value is not None:
                kwargs.setdefault(key, value)
        obj = cls(
            model, initial_params=result.initial_params,
            constraints=result.constraints, dependencies=deps,
            wave_range=wave_range, **kwargs,
        )
        obj.stage = stage if stage is not None else "saved_result_dependencies"
        obj.scale = _get(result, "scale")
        return obj

    @staticmethod
    def _infer_wave_range(sheap, fitter=None, result=None):
        """Prefer SHEAP's actual outer fitting limits to the builder window."""
        for source in (fitter, result):
            for attr in ("outer_limits", "inner_limits"):
                value = _get(source, attr)
                if value is not None and len(value) == 2:
                    return tuple(map(float, value))
        builder = _get(sheap, "modelbuild")
        for source in (builder, _get(builder, "kwargs"), _get(result, "model_keywords")):
            lo, hi = _get(source, "xmin"), _get(source, "xmax")
            if lo is not None and hi is not None:
                return float(lo), float(hi)
        raise ConversionError("Cannot infer model wavelength limits; specify wave_range=(xmin, xmax).")

    @classmethod
    def from_sheap(cls, sheap, *, wave_range=None, stage=None,
                   fit_kwargs=None, rebuild=False, mask_list=None, **kwargs):
        """Create a converter directly from a Sheapectral instance.

        Reuse its fitting_class when available (default stage "step1").
        Pickle-loaded objects without a fitter use result.initial_params and
        saved dependencies unless a specific stage has been requested.
        If only makemodel() has run, call fitmodel(run_fit=False), preserving
        the builder configuration and never executing an optimization.

        fit_kwargs: optional arguments passed to fitmodel(run_fit=False),
                    e.g. {"limits_overrides": ..., "profile": "gaussian"}.
                    If a fitter or result exists, use rebuild=True to apply
                    new settings deliberately.
        mask_list: SHEAP mask_list for the as-yet-unfitted data; fitted objects
                   instead reuse their actual mask and normalization.
        kwargs: forwarded to the converter, e.g. ignore_unsupported=True.
        """
        fitter = _get(sheap, "fitting_class")
        result = _get(sheap, "result")
        options = {} if fit_kwargs is None else dict(fit_kwargs)
        if "run_fit" in options:
            raise ConversionError("from_sheap always initializes with run_fit=False.")
        if options and (fitter is not None or result is not None) and not rebuild:
            raise ConversionError("fit_kwargs would be ignored for an existing model; use rebuild=True.")
        if rebuild or (fitter is None and result is None):
            if _get(sheap, "modelbuild") is None:
                raise ConversionError("Call sheap.makemodel(...) before from_sheap().")
            if not callable(_get(sheap, "fitmodel")):
                raise ConversionError("Expected a Sheapectral object with fitmodel().")
            sheap.fitmodel(run_fit=False, **options)
            fitter = _get(sheap, "fitting_class")
            if fitter is None:
                raise ConversionError("fitmodel(run_fit=False) did not create fitting_class.")
            # A prior result may belong to a previous model configuration.
            result = None
        if wave_range is None:
            wave_range = cls._infer_wave_range(sheap, fitter, result)
        if fitter is not None:
            obj = cls.from_fitter(fitter, wave_range=wave_range,
                                  stage="step1" if stage is None else stage, **kwargs)
            obj.source = "fitting_class"
        elif result is not None:
            obj = cls.from_result(result, wave_range=wave_range, stage=stage, **kwargs)
            obj.source = "result"
        else:
            raise ConversionError("No SHEAP model is available.")
        obj.sheap = sheap
        obj._source_fitter = fitter
        obj._source_result = result if fitter is None else None
        obj._mask_list = [] if mask_list is None else list(mask_list)
        obj._prepared_spectra = None
        obj.names = _get(sheap, "names")
        return obj

    def _prepare_sheap_spectra(self):
        """Get native normalized spectra, native bad-pixel mask and scale.

        Cache preparation once, outside the timed solver calls. No refit,
        wavelength rebinning or extra redshift/extinction correction is done.
        """
        if not hasattr(self, "sheap"):
            raise ConversionError("get_spectrum requires construction with from_sheap().")
        if self._prepared_spectra is not None:
            return self._prepared_spectra
        fitter = self._source_fitter
        result = self._source_result
        norm = _get(fitter, "norm_spec")
        bad = _get(fitter, "mask")
        scale = _get(fitter, "scale")
        if fitter is not None and norm is not None and bad is not None and scale is not None:
            if self._mask_list:
                raise ConversionError("Cannot replace the saved mask of a fitted model.")
            normalized = True
            data = norm
        elif fitter is not None:
            if not callable(_get(fitter, "_prep_data")):
                raise ConversionError("Fitter has no native _prep_data method.")
            # Use exactly SHEAP's preprocessing for an unfitted object.
            # Prefer its original limits so normalization is reproducible.
            inner = _get(fitter, "inner_limits")
            outer = _get(fitter, "outer_limits")
            _, bad, scale, data = fitter._prep_data(
                self.sheap.spectra.astype(np.float32),
                inner_limits=self.wave_range if inner is None else inner,
                outer_limits=self.wave_range if outer is None else outer,
                force_cut=False, mask_list=self._mask_list,
            )
            normalized = True
        else:
            if self._mask_list:
                raise ConversionError("Cannot replace the saved mask of a pickle-loaded model.")
            data = self.sheap.spectra
            bad = _get(result, "mask")
            scale = _get(result, "scale")
            normalized = False
        if data is None or bad is None or scale is None:
            raise ConversionError("Missing spectra, mask or normalization scale; cannot reproduce the SHEAP input.")
        if len(data.shape) != 3 or data.shape[1] != 3:
            raise ConversionError("Expected SHEAP spectra of shape (N,3,L).")
        if tuple(bad.shape) != (data.shape[0], data.shape[2]):
            raise ConversionError("SHEAP mask and spectra are not aligned; supply spectra/mask manually.")
        scale = _as_array(scale).reshape(-1)
        if len(scale) != data.shape[0]:
            raise ConversionError("SHEAP scale must contain one normalization per spectrum.")
        self.scale = scale
        self._prepared_spectra = (data, bad, scale, normalized)
        return self._prepared_spectra

    def get_spectrum(self, index=0, *, subtract_continuum=False, subtract_feii=False):
        """Return a solver-ready dict: wave, flux, error, mask (True = good).

        Flux and uncertainties are in the normalized units of initial_params.
        Optional subtraction uses the INITIAL non-line model, not best fits;
        for scientific benchmarks you may instead supply a common independently
        estimated continuum/Fe II and use it for every code.
        """
        data, bad, scale, normalized = self._prepare_sheap_spectra()
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise ConversionError("index must be an integer spectrum index.")
        if not 0 <= index < data.shape[0]:
            raise IndexError(f"Spectrum {index} outside [0, {data.shape[0]}).")
        if not np.isfinite(scale[index]) or scale[index] <= 0:
            raise ConversionError(f"Invalid SHEAP flux normalization for spectrum {index}.")
        w, y, e = _as_array(data[index]).copy()
        if not normalized:
            y /= scale[index]
            e /= scale[index]
        # SHEAP's native convention is True=bad. The converter uses True=good.
        w, y, e, good = self._data(w, y, e, ~np.asarray(bad[index], dtype=bool))
        if subtract_continuum or subtract_feii:
            model = self.evaluate(w[good], include_lines=False,
                                  include_continuum=subtract_continuum,
                                  include_feii=subtract_feii)
            y[good] -= model
        return dict(wave=w, flux=y, error=e, mask=good)

    def _resolve_dependencies(self):
        direct = {}
        for dep in self.dependencies:
            if len(dep) != 5 or dep[0] != "arithmetic":
                raise ConversionError(f"Unsupported SHEAP dependency: {dep!r}")
            _, target, source, op, val = dep
            target, source, val = int(target), int(source), float(val)
            if target in direct:
                raise ConversionError(f"Multiple dependencies for parameter {target}.")
            if not (0 <= target < len(self.initial_params) and 0 <= source < len(self.initial_params)):
                raise ConversionError(f"Invalid dependency index: {dep!r}")
            if op == "*":
                a, b = val, 0.
            elif op == "/" and val != 0:
                a, b = 1. / val, 0.
            elif op == "+":
                a, b = 1., val
            elif op == "-":
                a, b = 1., -val
            else:
                raise ConversionError(f"Unsupported dependency operation: {dep!r}")
            direct[target] = (source, a, b)
        cache = {}
        def resolve(i, trail=()):
            if i in trail:
                raise ConversionError(f"Cyclic SHEAP dependency: {trail + (i,)}")
            if i not in cache:
                if i not in direct:
                    cache[i] = Ref(i)
                else:
                    s, a, b = direct[i]
                    cache[i] = resolve(s, trail + (i,)).scaled(a, b)
            return cache[i]
        return [resolve(i) for i in range(len(self.initial_params))]

    def _extract_spaf(self, fn, idx, line, i):
        # SPAF_loglambda stores free amplitudes first, then shift and log10 FWHM.
        n = int(fn.n_free_amplitudes)
        if len(idx) != n + 2:
            raise ConversionError("Unexpected SPAF Gaussian parameter count.")
        param_names = list(getattr(fn, "param_names", []))
        if param_names and param_names[-2:] != ["vshift_kms", "fwhm_v_kms"]:
            raise ConversionError(f"Unexpected SPAF Gaussian parameters: {param_names}")
        centers = _as_array(_get(line, "center", fn.centers)).ravel()
        if len(centers) != len(fn.centers) or not np.allclose(centers, np.asarray(fn.centers), rtol=1e-6):
            raise ConversionError("SpectralLine centers disagree with SPAF centers.")
        names = _get(line, "region_lines")
        if not isinstance(names, (list, tuple, np.ndarray)) or len(names) != len(centers):
            names = [f"{_get(line, 'line_name', 'line')}_{w:.3f}" for w in centers]
        rules = {}
        for k, coeff, free in fn.amplitude_rules:
            k, free = int(k), int(free)
            if k in rules or not (0 <= k < len(centers) and 0 <= free < n):
                raise ConversionError("SPAF rules must map one peak amplitude per physical line.")
            rules[k] = self.refs[idx[free]].scaled(float(coeff))
        if set(rules) != set(range(len(centers))):
            raise ConversionError("Incomplete SPAF amplitude rules.")
        for k, rest in enumerate(centers):
            self.lines.append(GaussianLine(
                f"{_safe_name(names[k])}_p{i}_g{k}", float(rest),
                str(_get(line, "region", "")), str(_get(line, "component", "")),
                rules[k], self.refs[idx[n]], self.refs[idx[n + 1]]))

    def _extract_single(self, fn, idx, line, i):
        names = list(getattr(fn, "param_names", []))
        rest = float(_as_array(_get(line, "center")).ravel()[0])
        if len(idx) == 3 and names == ["amplitude", "center", "fwhm"]:
            coord = "linear"
        elif len(idx) == 3 and names == ["amplitude", "vshift_kms", "fwhm_v_kms"]:
            coord = "loglambda"
        else:
            raise ConversionError(f"Unknown standalone Gaussian parameterization: {names}; use group_method=True.")
        self.lines.append(GaussianLine(
            f"{_safe_name(_get(line, 'line_name', 'line'))}_p{i}",
            rest, str(_get(line, "region", "")), str(_get(line, "component", "")),
            *(self.refs[j] for j in idx), coordinate=coord))

    def _validate_initial(self):
        roots = {ref.root for ref in self.refs}
        for i in roots:
            lo, hi = self.bounds[i]
            if not lo <= self.initial_params[i] <= hi:
                raise ConversionError(f"Initial root parameter {i} outside its bounds.")

    def _full(self, p):
        p = _as_array(p)
        if p.shape != self.initial_params.shape:
            raise ConversionError("Expected full-length SHEAP parameter vector.")
        return np.array([r.value(p) for r in self.refs])

    def _value_bounds(self, ref, kind):
        start = ref.value(self.initial_params)
        lo, hi = ref.bounds(self.bounds)
        if kind == "velocity":
            return start / self.c_kms, lo / self.c_kms, hi / self.c_kms
        if kind == "width":
            factor = FWHM_TO_SIGMA / self.c_kms
            return tuple(float(factor * 10.**x) for x in (start, lo, hi))
        return start, lo, hi

    def _require_log_gaussians(self):
        if any(x.coordinate != "loglambda" for x in self.lines):
            raise ConversionError("External adapters require log-lambda SPAF Gaussian profiles (group_method=True).")

    @staticmethod
    def _fixed(ref, bounds):
        return ref.a == 0 or bounds[ref.root, 0] == bounds[ref.root, 1]

    def line_table(self):
        """Normalized physical start/bound table, one row per Gaussian."""
        import pandas as pd
        data = []
        for line in self.lines:
            row = dict(name=line.name, wavelength=line.wavelength,
                       region=line.region, component=line.component, coordinate=line.coordinate)
            for kind, ref in (("amplitude", line.amplitude), ("shift", line.shift), ("width", line.width)):
                lo, hi = ref.bounds(self.bounds)
                start = ref.value(self.initial_params)
                if kind == "width" and line.coordinate == "loglambda":
                    start, lo, hi = (10.**x for x in (start, lo, hi))
                row.update({kind: start, kind+"_min": lo, kind+"_max": hi, kind+"_root": ref.root,
                            kind+"_factor": ref.a, kind+"_offset": ref.b, kind+"_fixed": self._fixed(ref, self.bounds)})
            data.append(row)
        return pd.DataFrame(data)

    def component_table(self):
        """Profile inventory, including optional continuum and Fe II."""
        import pandas as pd
        return pd.DataFrame([dict(profile=p.name, kind=p.kind, region=_get(p.line,"region"),
                                  indices=tuple(p.indices), template_info=_get(p.line,"template_info"))
                             for p in self.profiles])

    def evaluate_lines(self, wave, params=None):
        """Expanded Gaussian model, independent of JAX."""
        wave = _as_array(wave)
        p = self.initial_params if params is None else _as_array(params)
        out = np.zeros_like(wave)
        for line in self.lines:
            a, v, wid = (r.value(p) for r in (line.amplitude, line.shift, line.width))
            if line.coordinate == "loglambda":
                u = self.c_kms * np.log(wave / line.wavelength) - v
                sigma = 10.**wid * FWHM_TO_SIGMA
            else:
                u = wave - v
                sigma = wid * FWHM_TO_SIGMA
            out += a * np.exp(-0.5 * (u/sigma)**2)
        return out

    @staticmethod
    def _component_kinds(full_model=False, include_continuum=False,
                         include_feii=False, include_balmer=False, include_host=False):
        kinds = set()
        if full_model or include_continuum:
            kinds.add("continuum")
        if full_model or include_feii:
            kinds.add("feii")
        if full_model or include_balmer:
            kinds.update(("balmer_cont", "balmer_highorder"))
        if full_model or include_host:
            kinds.add("host")
        return kinds

    def evaluate(self, wave, params=None, *, include_lines=True, include_continuum=False,
                 include_feii=False, include_balmer=False, include_host=False, full_model=False):
        """Evaluate selected additive components using SHEAP's NumPy profiles."""
        p = self.initial_params if params is None else _as_array(params)
        full = self._full(p)
        wave = _as_array(wave)
        out = self.evaluate_lines(wave, p) if include_lines else np.zeros_like(wave)
        kinds = self._component_kinds(full_model, include_continuum, include_feii,
                                      include_balmer, include_host)
        for profile in self.profiles:
            if profile.kind in kinds:
                fn = getattr(profile.function, "numpy_model", None)
                if fn is None:
                    raise ConversionError(f"Profile {profile.name!r} has no NumPy evaluator; cannot include it without changing the benchmark.")
                out += _as_array(fn(wave, full[profile.indices]))
        return out

    def _fit_roots(self, kinds):
        active = [r for line in self.lines for r in (line.amplitude, line.shift, line.width)]
        for profile in self.profiles:
            if profile.kind in kinds:
                active.extend(self.refs[j] for j in profile.indices)
        return sorted({r.root for r in active if not self._fixed(r, self.bounds)})

    def validate_lines(self, wave, params=None, *, rtol=5e-6, atol=1e-9):
        """Compare expanded Gaussian sum against original SHEAP profile functions."""
        p = self.initial_params if params is None else _as_array(params)
        full = self._full(p); wave = _as_array(wave)
        original = np.zeros_like(wave)
        for profile in self.profiles:
            if profile.kind == "line":
                fn = getattr(profile.function, "numpy_model", None) or profile.function
                original += np.asarray(fn(wave, full[profile.indices]), dtype=float)
        converted = self.evaluate_lines(wave, p)
        residual = converted - original
        return dict(passed=bool(np.allclose(converted, original, rtol=rtol, atol=atol)),
                    max_abs=float(np.max(np.abs(residual))), rms=float(np.sqrt(np.mean(residual**2))),
                    original=original, converted=converted)

    def _data(self, wave, flux, error, mask=None):
        w, y, e = map(_as_array, (wave, flux, error))
        if w.ndim != 1 or w.shape != y.shape or w.shape != e.shape:
            raise ConversionError("wave, flux, error must be 1D and equal-length.")
        good = np.isfinite(w) & np.isfinite(y) & np.isfinite(e) & (e > 0)
        good &= (w >= self.wave_range[0]) & (w <= self.wave_range[1])
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            if m.shape != w.shape:
                raise ConversionError("mask must be a Boolean good-pixel array.")
            good &= m
        if not np.any(good):
            raise ConversionError("No valid pixels in the requested window.")
        return w, y, e, good

    def _resolve_fit_data(self, wave=None, flux=None, error=None, *, index=None, mask=None):
        """Resolve index-only calls or explicit arrays, retaining the SHEAP mask."""
        if isinstance(wave, (int, np.integer)) and not isinstance(wave, (bool, np.bool_)) and flux is None and error is None:
            if index is not None:
                raise ConversionError("Specify the spectrum index only once.")
            index, wave = int(wave), None
        supplied = (wave is not None, flux is not None, error is not None)
        if not any(supplied):
            data = self.get_spectrum(0 if index is None else index)
            good = data["mask"]
            if mask is not None:
                extra = np.asarray(mask, dtype=bool)
                if extra.shape != good.shape:
                    raise ConversionError("Additional good-pixel mask must match the SHEAP spectrum.")
                good = good & extra
            return (*self._data(data["wave"], data["flux"], data["error"], good), True)
        if not all(supplied):
            raise ConversionError("Supply wave, flux and error together, or use index=... with from_sheap().")
        if index is not None:
            raise ConversionError("Specify either explicit wave/flux/error or index, not both.")
        return (*self._data(wave, flux, error, mask), False)

    def fit_scipy(self, wave=None, flux=None, error=None, *, index=None, mask=None,
                  include_continuum=False, include_feii=False, include_balmer=False,
                  include_host=False, full_model=None, loss="linear", **kwargs):
        """SciPy least_squares from SHEAP's initial raw free roots.

        Index-only calls include all supported components by default;
        explicit arrays default to line-only for backwards compatibility.
        loss="logcosh" uses the SHEAP objective up to a constant factor.
        """
        total_start = perf_counter()
        w, y, e, good, automatic = self._resolve_fit_data(wave, flux, error, index=index, mask=mask)
        from scipy.optimize import least_squares
        full_model = automatic if full_model is None else bool(full_model)
        options = dict(include_continuum=include_continuum, include_feii=include_feii,
                       include_balmer=include_balmer, include_host=include_host,
                       full_model=full_model)
        kinds = self._component_kinds(full_model, include_continuum, include_feii,
                                      include_balmer, include_host)
        free = self._fit_roots(kinds)
        p0 = self.initial_params.copy()
        def unpack(x):
            p = p0.copy(); p[free] = x
            return p
        def residual(x):
            p = unpack(x)
            r = (self.evaluate(w[good], p, **options) - y[good])/e[good]
            if loss == "logcosh":
                z = np.abs(r)
                lc = np.where(z < 1e-4, 0.5*z*z, z + np.log1p(np.exp(-2*z)) - np.log(2))
                return np.sign(r)*np.sqrt(2*np.maximum(lc, 0))
            return r
        if not free:
            raise ConversionError("No free parameters in selected model.")
        start = perf_counter()
        result = least_squares(residual, p0[free], bounds=(self.bounds[free,0],self.bounds[free,1]),
                               loss="linear" if loss=="logcosh" else loss, **kwargs)
        elapsed = perf_counter()-start
        p = unpack(result.x)
        model = self.evaluate(w, p, **options)
        return dict(result=result, params=self._full(p), model=model, wave=w, goodpixels=good,
                    chi2=float(np.sum(((model[good]-y[good])/e[good])**2)),
                    n_free=len(free), seconds=elapsed, total_seconds=perf_counter()-total_start, success=bool(result.success),
                    mode="shared-sheap-components" if full_model or kinds else "lines-only")

    def _line_refs(self):
        self._require_log_gaussians()
        return [(line, kind, ref, f"g{i}_{suffix}")
                for i, line in enumerate(self.lines)
                for kind, ref, suffix in (("amplitude", line.amplitude, "scale"),
                                           ("velocity", line.shift, "dwave"),
                                           ("width", line.width, "sigma"))]

    def to_lmfit(self):
        """Exact PyQSOFit Gaussian parameter ordering, starts, bounds and ties.

        There must be no root shared between different physical parameter types.
        Nonlinear width expressions preserve affine ties in raw log10(FWHM).
        """
        from lmfit import Parameters
        entries = self._line_refs()
        params = Parameters()
        representatives = {}
        root_kinds = {}
        for _, kind, ref, name in entries:
            v, lo, hi = self._value_bounds(ref, kind)
            fixed = self._fixed(ref, self.bounds)
            if fixed:
                params.add(name, value=v, vary=False)
                continue
            if not np.isfinite(v) or not lo <= v <= hi:
                raise ConversionError(f"Invalid transformed start/bounds for {name}.")
            prev = root_kinds.setdefault(ref.root, kind)
            if prev != kind:
                raise ConversionError("A shared SHEAP root across distinct physical parameter types cannot be exported.")
            params.add(name, value=v, min=lo, max=hi)
            representatives.setdefault((kind, ref.root), (name, ref))
        for _, kind, ref, name in entries:
            if self._fixed(ref, self.bounds):
                continue
            master, mr = representatives[(kind, ref.root)]
            if master == name:
                continue
            a = ref.a / mr.a
            b = ref.b - a * mr.b
            if kind == "velocity":
                expr = f"({a!r})*{master}+({b/self.c_kms!r})"
            elif kind == "width":
                k = FWHM_TO_SIGMA / self.c_kms
                multiplier = float(k**(1-a) * 10.**b)
                expr = f"({multiplier!r})*{master}**({a!r})"
            else:
                expr = f"({a!r})*{master}+({b!r})"
            # Only root bounds govern the fit; expression already enforces them.
            params[name].set(min=-np.inf, max=np.inf, expr=expr)
        params.update_constraints()
        return params

    def fit_pyqsofit(self, wave=None, flux=None, error=None, *, index=None, mask=None,
                      full_model=None, method="leastsq", **kwargs):
        """PyQSOFit Gaussian kernel and lmfit, with optional shared non-line profiles.

        Index-only calls fit the complete supported SHEAP model by default.
        In full_model mode the continuum, host, Fe II and Balmer predictions
        use SHEAP's NumPy evaluators; this is a *hybrid shared-model benchmark*,
        NOT PyQSOFit's native sequential decomposition. Explicit arrays default
        to the original line-only native residual. Use fit_pyqsofit_native()
        to benchmark QSOFit.Fit with its own decomposition and templates.
        """
        total_start = perf_counter()
        w, y, e, good, automatic = self._resolve_fit_data(wave, flux, error, index=index, mask=mask)
        from pyqsofit.PyQSOFit import QSOFit
        from lmfit import minimize, Parameters
        self._require_log_gaussians()
        full_model = automatic if full_model is None else bool(full_model)
        kwargs.setdefault("calc_covar", False)
        instance = QSOFit.__new__(QSOFit)
        if not hasattr(instance, "_residual_line"):
            raise ConversionError("Installed PyQSOFit has an incompatible line-residual interface.")
        centers = np.log([line.wavelength for line in self.lines])
        if full_model and any(p.kind != "line" for p in self.profiles):
            # Use raw roots to preserve ties between lines and non-line profiles.
            free = self._fit_roots(self._component_kinds(True))
            params = Parameters()
            for i in free:
                lo, hi = self.bounds[i]
                params.add(f"p{i}", value=float(self.initial_params[i]), min=lo, max=hi)
            def unpack(q):
                p = self.initial_params.copy()
                for i in free:
                    p[i] = q[f"p{i}"].value
                return p
            def predict(x, ln_x, p):
                gauss = np.array([[line.amplitude.value(p),
                                   centers[i]+line.shift.value(p)/self.c_kms,
                                   10.**line.width.value(p)*FWHM_TO_SIGMA/self.c_kms]
                                  for i,line in enumerate(self.lines)])
                return instance._Manygauss(ln_x, gauss) + self.evaluate(x, p, include_lines=False, full_model=True)
            wg, yg, eg = w[good], y[good], e[good]
            log_wg = np.log(wg)
            def residual(q):
                return (yg-predict(wg, log_wg, unpack(q)))/eg
            t = perf_counter()
            result = minimize(residual, params, method=method, **kwargs)
            elapsed = perf_counter()-t
            p = unpack(result.params)
            model = predict(w, np.log(w), p)
            mode = "hybrid-shared-sheap-components"
            fitted_params = self._full(p)
        else:
            params = self.to_lmfit()
            args = (np.log(w[good]), y[good], e[good], centers)
            t = perf_counter()
            result = minimize(instance._residual_line, params, args=args, method=method, **kwargs)
            elapsed = perf_counter()-t
            fitted = np.asarray(list(result.params.valuesdict().values())).reshape(-1, 3)
            fitted[:, 1] += centers
            model = np.asarray(instance._Manygauss(np.log(w), fitted))
            mode = "native-pyqsofit-lines"
            fitted_params = result.params
        return dict(result=result, params=fitted_params, model=model, wave=w, goodpixels=good,
                    chi2=float(np.sum(((model[good]-y[good])/e[good])**2)),
                    n_free=int(result.nvarys), seconds=elapsed, total_seconds=perf_counter()-total_start, success=bool(result.success), mode=mode)

    @staticmethod
    def _download_qsopar_template(destination):
        """Download the official parameter FITS once, using an atomic cache."""
        from tempfile import TemporaryDirectory
        from urllib.request import urlretrieve

        destination = Path(destination).resolve()
        url = ("https://raw.githubusercontent.com/legolason/PyQSOFit/"
               "master/src/pyqsofit/qsopar.fits")
        if destination.is_file():
            return destination
        try:
            # Download to a temporary file in the same directory. An
            # interrupted or invalid transfer must not become the cache.
            with TemporaryDirectory(prefix=".qsopar-download-",dir=destination.parent) as tmp:
                partial = Path(tmp)/"qsopar.fits"
                urlretrieve(url,str(partial))
                with partial.open("rb") as stream:
                    signature = stream.read(9)
                if signature != b"SIMPLE  =" or partial.stat().st_size < 2880 or partial.stat().st_size % 2880:
                    raise ConversionError("Downloaded qsopar.fits is not a valid FITS file header/block.")
                if not destination.is_file():
                    partial.replace(destination)
        except OSError as exc:
            raise ConversionError(
                f"Could not download PyQSOFit qsopar.fits to {destination}. "
                "Check internet access and directory permissions, or provide "
                "parameter_template='/path/to/qsopar.fits'."
            ) from exc
        return destination

    @staticmethod
    def _resolve_qsopar_template(package_dir, parameter_template=None, *,
                                 download_missing=True):
        """Find the native PyQSOFit parameter file or download it once.

        Existing local files always take precedence. If the normal search
        fails, retrieve the official master qsopar.fits in the working
        directory before timing QSOFit.Fit. To work offline or pin a
        configuration to a specific release, use download_missing=False
        or supply an existing explicit parameter_template.
        """
        if parameter_template is not None:
            chosen = Path(parameter_template).expanduser().resolve()
            if chosen.is_dir():
                chosen = chosen/"qsopar.fits"
            if not chosen.is_file():
                # A missing standard filename may be fetched to its requested
                # directory. Never overwrite or populate an arbitrary custom
                # parameter-template filename with unrelated defaults.
                if download_missing and chosen.name == "qsopar.fits" and chosen.parent.is_dir():
                    return SheapModelConverter._download_qsopar_template(chosen)
                raise ConversionError(f"PyQSOFit parameter_template not found: {chosen}")
            return chosen
        package = Path(package_dir).resolve()
        cwd = Path.cwd()
        module_file = globals().get("__file__")
        converter_dir = Path(module_file).resolve().parent if module_file else cwd
        candidates = [package/"qsopar.fits", package/"data"/"qsopar.fits",
                      cwd/"qsopar.fits", converter_dir/"qsopar.fits"]
        # In editable/source installs the repository root may also contain
        # the native file. Do not recursively search unrelated directories.
        for parent in (package.parent,package.parent.parent):
            if (parent/"setup.py").is_file() or (parent/"pyproject.toml").is_file():
                candidates += [parent/"qsopar.fits",parent/"example"/"qsopar.fits"]
        candidates = list(dict.fromkeys(candidates))
        chosen = next((p for p in candidates if p.is_file()),None)
        if chosen is not None:
            return chosen.resolve()
        if download_missing:
            return SheapModelConverter._download_qsopar_template(cwd/"qsopar.fits")
        searched = "\n  ".join(map(str,candidates))
        raise ConversionError(
            "Could not find PyQSOFit's original qsopar.fits. Some installed "
            "versions omit this data file. Enable download_parameter_template "
            "or pass parameter_template='/path/to/qsopar.fits'. Official master copy: "
            "https://raw.githubusercontent.com/legolason/PyQSOFit/master/src/pyqsofit/qsopar.fits"
            f"\nSearched:\n  {searched}"
        )

    def fit_pyqsofit_native(self, wave=None, flux=None, error=None, *, index=None,
                            mask=None, parameter_template=None, strict=True,
                            allow_model_difference=False, host_prior=None,
                            host_type=None, qso_type=None,
                            download_parameter_template=True,
                            convert_balmer_highorder=True, **kwargs):
        """Run the stock QSOFit.Fit pipeline on already corrected SHEAP data.

        The Gaussian configuration is generated from SHEAP. Native continuum,
        Fe II and host decomposition use PyQSOFit's own templates and algorithm;
        When SHEAP includes BalHiOrd, by default approximate its actual template
        with tied Gaussian emission lines (shared scale ratios, width and shift).
        Set convert_balmer_highorder=False to omit this component as before.
        This is a different model/pipeline, not an exact shared-model optimizer benchmark.
        Set allow_model_difference=True to acknowledge these differences.

        If SHEAP includes a host, default to native prior-informed PCA
        decomposition (host_prior=True, host_type="PCA", qso_type="CZBIN1").
        Choose qso_type="DZBIN1" to use the other supported prior basis, or
        host_prior=False to opt out (native BC03/global defaults). Host
        decomposition is never enabled for a SHEAP model without a host.

        Missing qsopar.fits is downloaded from the official PyQSOFit master
        branch only if no local copy is found. The cached file is reused.
        Set download_parameter_template=False to disable network access.
        Network/setup time is excluded from "seconds" but included in
        "total_seconds" and measured separately in "template_lookup_seconds".
        """
        total_start = perf_counter()
        from tempfile import TemporaryDirectory
        from inspect import getfile
        from pyqsofit.PyQSOFit import QSOFit
        w, y, e, good, _ = self._resolve_fit_data(wave, flux, error, index=index, mask=mask)
        self._require_log_gaussians()
        if not allow_model_difference:
            raise ConversionError("Native PyQSOFit uses its own continuum and host/Fe/Balmer templates. "
                                  "Set allow_model_difference=True or use fit_pyqsofit for the shared model.")
        if np.any(np.diff(w[good]) <= 0):
            raise ConversionError("Native PyQSOFit requires sorted, unique wavelengths.")
        kinds = {p.kind for p in self.profiles}
        has_host = "host" in kinds
        if host_prior is not None and not isinstance(host_prior, (bool, np.bool_)):
            raise ConversionError("host_prior must be True, False or None (automatic).")
        use_prior = has_host and (host_prior is None or bool(host_prior))
        # Prior_decomp in PyQSOFit uses PCA templates, with trained priors
        # available for CZBIN1 and DZBIN1. CZBIN1 is its own default.
        native_host_type = ("PCA" if use_prior else "BC03") if host_type is None else str(host_type)
        native_qso_type = ("CZBIN1" if use_prior else "global") if qso_type is None else str(qso_type)
        if use_prior:
            native_host_type = native_host_type.upper()
            native_qso_type = native_qso_type.upper()
            if native_host_type != "PCA":
                raise ConversionError('Prior-informed PyQSOFit host decomposition requires host_type="PCA". '
                                      'Remove host_type="BC03", or set host_prior=False to use BC03.')
            if native_qso_type not in ("CZBIN1", "DZBIN1"):
                raise ConversionError('PyQSOFit host_prior=True requires qso_type="CZBIN1" or "DZBIN1".')
        notes = ["Native PyQSOFit uses sequential continuum/host and emission-line fitting, "
                 "and its own continuum fitting windows, initialization and templates."]
        if "continuum" not in kinds:
            notes.append("PyQSOFit still fits a power-law continuum even when none is present in SHEAP.")
        if has_host:
            notes.append("Host decomposition uses native PyQSOFit galaxy/QSO bases, not SHEAP SSP weights.")
            if use_prior:
                notes.append(f"Prior-informed host PCA decomposition enabled with QSO basis {native_qso_type}.")
        elif host_prior is not None and bool(host_prior):
            notes.append("No SHEAP host component: host_prior disabled along with host decomposition.")
        if "feii" in kinds:
            notes.append("Native Fe II uses PyQSOFit UV/optical templates and may fit different ranges.")
        if "balmer_cont" in kinds:
            notes.append("Balmer continuum uses PyQSOFit's own parameterization.")
        table_start = perf_counter()
        table = self.to_pyqsofit(strict=strict, convert_balmer_highorder=convert_balmer_highorder)
        line_table_seconds = perf_counter()-table_start
        balmer_info = table.attrs.get("balmer_highorder", [])
        notes.extend(table.attrs.get("conversion_warnings", []))
        if "balmer_highorder" in kinds and not convert_balmer_highorder:
            notes.append("Independent SHEAP BalHiOrd template omitted (convert_balmer_highorder=False).")
        n_gaussians = int(table.ngauss.sum())
        # Use the installed package for native spectral template lookup,
        # regardless of the location of its original parameter configuration.
        package = Path(getfile(QSOFit)).resolve().parent
        template_start = perf_counter()
        parameter_template = self._resolve_qsopar_template(
            package,parameter_template,download_missing=download_parameter_template)
        template_lookup_seconds = perf_counter()-template_start
        defaults = dict(nsmooth=None, and_mask=False, or_mask=False, reject_badpix=False,
                        deredden=False, wave_range=None, wave_mask=None,
                        decompose_host=has_host, host_prior=use_prior,
                        host_type=native_host_type, qso_type=native_qso_type,
                        Fe_uv_op=("feii" in kinds),
                        poly=False, BC=("balmer_cont" in kinds), rej_abs_conti=False,
                        rej_abs_line=False, MC=False, MCMC=False, epsilon_jitter=0.,
                        linefit=True, save_result=False, plot_fig=False,
                        save_fig=False, plot_corner=False, verbose=False)
        # Allow native host basis options/tolerances, but no second preparation,
        # resampling/rejection, template replacement or extra sampling.
        forbidden = set(kwargs) & (set(defaults) | {"param_file_name", "initial_guess"})
        if forbidden:
            raise ConversionError(f"Cannot override shared benchmark settings: {forbidden}")
        with TemporaryDirectory(prefix="sheap_pyqsofit_") as tmp:
            par = Path(tmp)/"qsopar.fits"
            self.write_qsopar(par, template=parameter_template, strict=strict, _table=table)
            qso = QSOFit(w[good].copy(), y[good].copy(), e[good].copy(), 0.,
                         path=str(package))
            t = perf_counter()
            qso.Fit(param_file_name=str(par), **defaults, **kwargs)
            elapsed = perf_counter()-t
        native_wave = _as_array(qso.wave)
        same_pixels = bool(np.allclose(native_wave, w[good], rtol=0, atol=1e-9)) if native_wave.shape == w[good].shape else False
        if not same_pixels:
            notes.append("PyQSOFit changed the fitted pixel set; compare timings/chi-square only after accounting for this.")
        original_flux = np.interp(native_wave, w[good], y[good])
        # qso.flux is the actual flux after native host subtraction.
        # Restore the removed host to the additive model before computing chi2.
        host = original_flux - _as_array(qso.flux)
        continuum = _as_array(qso.f_conti_model)
        lines = _as_array(qso.f_line_model)
        model = host + continuum + lines
        host_decomposed = bool(getattr(qso, "decomposed", False)) if has_host else False
        if has_host and not host_decomposed:
            notes.append("The native host decomposition did not report successful decomposition; "
                         "this is not a successful full host-model benchmark fit.")
        if not np.isfinite(model).all():
            notes.append("Native PyQSOFit returned nonfinite fitted flux.")
        native_err = _as_array(qso.err)
        warnings.warn(" ".join(dict.fromkeys(notes)), stacklevel=2)
        comp_result = np.asarray(getattr(qso, "comp_result", []))
        line_success = (comp_result.size > 0 and comp_result.size % 7 == 0
                        and np.all(comp_result.reshape(-1, 7)[:, 1].astype(float) == 1))
        cont_success = bool(getattr(getattr(qso, "conti_fit", None), "success", False))
        # z=0 was passed solely to avoid reapplying the frame correction;
        # absolute luminosities/black-hole estimates are not benchmark products.
        native_fit_success = bool(np.isfinite(model).all() and cont_success and line_success
                                  and len(np.ravel(getattr(qso,"gauss_result",[])))==3*n_gaussians)
        return dict(result=qso, model=model, wave=native_wave, flux=original_flux,
                    error=native_err, host=host, continuum=continuum, lines=lines,
                    chi2=float(np.sum(((model-original_flux)/native_err)**2)),
                    seconds=elapsed, total_seconds=perf_counter()-total_start,
                    success=native_fit_success and (not has_host or host_decomposed),
                    native_fit_success=native_fit_success,
                    host_requested=has_host, host_prior=use_prior,
                    host_type=native_host_type if has_host else None,
                    qso_type=native_qso_type if has_host else None,
                    host_decomposed=host_decomposed,
                    same_pixels=same_pixels, n_pixels=len(native_wave),
                    parameter_template=str(parameter_template),
                    template_lookup_seconds=template_lookup_seconds,
                    line_table_seconds=line_table_seconds,
                    balmer_highorder_converted=any(info.get("n_lines", 0)>0 for info in balmer_info),
                    balmer_highorder=balmer_info,
                    n_gaussians=n_gaussians,
                    mode="native-pyqsofit-pipeline", conversion_warnings=list(dict.fromkeys(notes)))

    def _balmer_highorder_gaussians(self, profile):
        """Approximate the bundled BalHiOrd template with tied log-lambda Gaussians.

        Derive peak-scale ratios by nonnegative least squares from the *unfitted*
        template file, not from the observed spectrum or fitted SHEAP parameters.
        The jax_0.11 template starts at H8 (no H-epsilon). Its isolated H8 line
        determines the actual template wavelength zero point and Gaussian width;
        the nominal intrinsic width metadata is used for SHEAP's extra smoothing.
        """
        from scipy.optimize import least_squares, nnls

        fn = profile.function
        if list(getattr(fn, "param_names", [])) != ["logamp", "logFWHM", "vshift_kms"]:
            raise ConversionError("Unexpected BalHiOrd parameter order; cannot convert safely.")
        meta = _get(fn, "template_info", {}) or {}
        cfg = _get(profile.line, "template_info", {}) or {}
        filename = _get(meta, "file") or _get(cfg, "file")
        if filename is None:
            try:
                from sheap.Profiles.profiles_templates import TEMPLATES
                filename = TEMPLATES["BalHiOrd"]["file"]
            except (ImportError, KeyError) as exc:
                raise ConversionError("Missing original BalHiOrd template file; cannot infer line ratios.") from exc
        try:
            filename = Path(filename)
            stat = filename.stat()
        except (OSError, TypeError) as exc:
            raise ConversionError(f"Cannot read original BalHiOrd template: {filename!r}.") from exc
        refs = [self.refs[j] for j in profile.indices]
        if len(refs) != 3 or any(self._fixed(r, self.bounds) for r in refs):
            raise ConversionError("Native BalHiOrd conversion requires three varying parameters.")
        # Native ties cannot express a template log-amplitude or width tied to another profile.
        other_roots = {self.refs[j].root for p in self.profiles if p is not profile for j in p.indices}
        if len({r.root for r in refs}) != 3 or any(r.root in other_roots for r in refs):
            raise ConversionError("BalHiOrd shares parameter roots with another component; native conversion cannot preserve those ties.")
        values = np.array([[r.value(self.initial_params), *r.bounds(self.bounds)] for r in refs])
        if not np.isfinite(values).all():
            raise ConversionError("Finite BalHiOrd parameter starts and bounds are required.")
        nominal_sigma = self._template_intrinsic_sigma(profile)
        central_wl = float(_get(meta, "central_wl", _get(cfg, "central_wl", 3675.0)))
        key = (id(fn), str(filename.resolve()), stat.st_mtime_ns, self.wave_range,
               tuple(values.ravel()), nominal_sigma, central_wl, self.c_kms)
        cache = getattr(self, "_balmer_highorder_cache", {})
        if key in cache:
            return cache[key]

        try:
            raw = np.loadtxt(filename, comments="#")
        except (OSError, ValueError) as exc:
            raise ConversionError(f"Invalid BalHiOrd template: {filename}.") from exc
        if raw.ndim != 2 or raw.shape[1] < 2 or len(raw) < 20:
            raise ConversionError("Expected original BalHiOrd wavelength/flux columns.")
        w, flux = raw[:, 0], raw[:, 1]
        if (not np.isfinite(raw[:, :2]).all() or np.any(w <= 0) or np.any(np.diff(w) <= 0)
                or np.any(flux < 0) or np.max(flux) <= 0):
            raise ConversionError("BalHiOrd template grid or flux is invalid.")

        # Fit the isolated H8 peak in the actual template. The template uses
        # air-like wavelengths and need not have exactly its nominal FWHM.
        anchor = (w >= 3870.) & (w <= 3910.)
        if np.count_nonzero(anchor) < 8 or np.max(flux[anchor], initial=0.) <= 0:
            raise ConversionError("BalHiOrd template has no measurable isolated H8 line.")
        x8, y8 = w[anchor], flux[anchor]
        peak8 = float(np.max(y8))
        def residual_h8(p):
            amp, center, sigma_v = p
            return amp*np.exp(-.5*(self.c_kms*np.log(x8/center)/sigma_v)**2)-y8/peak8
        fit = least_squares(residual_h8, [1., np.clip(x8[np.argmax(y8)],3883.,3894.),
                                         np.clip(nominal_sigma,100.,1500.)],
                            bounds=([0., 3883., 30.], [2., 3894., 1500.]))
        if not fit.success:
            raise ConversionError("Could not determine intrinsic BalHiOrd H8 width.")
        _, center8, sigma8 = fit.x
        intrinsic = float(sigma8 / self.c_kms)
        edge = center8*(1.-4./8.**2)
        # Dense unresolved transitions near the series limit are represented
        # on a coarser high-n grid. All nonzero coefficients are tied later.
        orders = np.r_[np.arange(8, 51), 60, 80, 120, 200, 1000]
        centers = edge / (1.-4./orders.astype(float)**2)
        design = np.exp(-.5*(np.log(w[:, None]/centers[None, :])/intrinsic)**2)
        target = flux / np.max(flux)
        try:
            weights, _ = nnls(design, target, maxiter=10000)
        except RuntimeError as exc:
            raise ConversionError("Could not decompose BalHiOrd into nonnegative tied Gaussian scales.") from exc
        keep = weights > max(weights.max()*1e-7, 0.)
        if not np.any(keep):
            raise ConversionError("No positive BalHiOrd Gaussian coefficients recovered.")
        orders, centers, weights = orders[keep], centers[keep], weights[keep]
        intrinsic_error = float(np.linalg.norm(design[:, keep] @ weights-target) / np.linalg.norm(target))
        weights /= weights.max()

        # SHEAP adds an FFT convolution in linear wavelength at central_wl.
        # Match the effective common log-lambda width at the template reference
        # wavelength; this is approximate away from it and for clipped templates.
        def effective_sigma(logfwhm):
            sigma_model = 10.**logfwhm / 2.355
            delta2 = 10.*np.logaddexp(0., (sigma_model**2-nominal_sigma**2)/10.)
            return float(np.sqrt(intrinsic**2+delta2/self.c_kms**2))
        sig0, sigmin, sigmax = map(effective_sigma, values[1])
        if not 0 < sigmin < sigmax or not sigmin <= sig0 <= sigmax:
            raise ConversionError("BalHiOrd effective width bounds collapsed after intrinsic broadening.")

        # Calibrate the common peak normalization against the true SHEAP unit
        # amplitude model at its initial width, on this converter's fit window.
        # No observed data or best-fit parameters enter this calculation.
        lo, hi = self.wave_range
        grid = np.linspace(lo, hi, min(20000, max(200, int((hi-lo)/.5)+1)))
        evaluator = getattr(fn, "numpy_model", None)
        if not callable(evaluator):
            raise ConversionError("BalHiOrd needs its native NumPy evaluator for normalization.")
        native = _as_array(evaluator(grid, np.array([0., values[1, 0], 0.])))
        if native.shape != grid.shape or not np.isfinite(native).all():
            raise ConversionError("Invalid BalHiOrd unit-amplitude prediction.")
        if np.linalg.norm(native) == 0.:
            info = dict(profile=profile.name, n_lines=0, reason="No BalHiOrd flux in the fitting window at the initial width.")
            result = ([], info, ["BalHiOrd has no template flux in the selected fitting window; no Gaussian rows added."])
        else:
            shape = np.exp(-.5*(np.log(grid[:, None]/centers[None, :])/sig0)**2) @ weights
            denom = float(shape @ shape)
            if denom <= 0. or not np.isfinite(denom):
                raise ConversionError("BalHiOrd Gaussian approximation has no support in the fitting window.")
            scale = float(shape @ native / denom)
            if scale <= 0 or not np.isfinite(scale):
                raise ConversionError("Cannot match BalHiOrd unit-amplitude normalization.")
            seed_error = float(np.linalg.norm(scale*shape-native) / np.linalg.norm(native))
            amps = scale*np.power(10., values[0])
            if not np.isfinite(amps).all() or not 0 < amps[1] < amps[2]:
                raise ConversionError("Invalid transformed BalHiOrd normalization limits.")
            v0, vlo, vhi = values[2] / self.c_kms
            voff = max(abs(vlo), abs(vhi))
            if voff <= 0:
                raise ConversionError("BalHiOrd velocity bounds must allow a varying shift.")
            rows = []
            for n, center, ratio in zip(orders, centers, weights):
                a0, amin, amax = amps*ratio
                rows.append(dict(lambda_=float(center), linename=f"BalHiOrd_H{n}", ngauss=1,
                                 inisca=a0, minsca=amin, maxsca=amax, inisig=sig0,
                                 minsig=sigmin, maxsig=sigmax, voff=voff, vary=1, fvalue=float(ratio)))
            info = dict(profile=profile.name, n_lines=len(rows), orders=orders.tolist(),
                        centers=centers.tolist(), peak_ratios=weights.tolist(),
                        intrinsic_fwhm_kms=float(sigma8/FWHM_TO_SIGMA),
                        seed_fwhm_kms=float(sig0*self.c_kms/FWHM_TO_SIGMA),
                        intrinsic_relative_l2=intrinsic_error, seed_relative_l2=seed_error)
            notes = [f"BalHiOrd expanded to {len(rows)} tied Gaussian rows with three free parameters; "
                     f"relative L2 error versus the native initial template is {seed_error:.3g} "
                     f"(intrinsic template: {intrinsic_error:.3g}). "
                     "Native emission-line fitting approximates the template broadening and normalization bounds."]
            issues = []
            if abs(v0)>1e-12:
                issues.append("BalHiOrd: native initial velocity is zero instead of the SHEAP start.")
            if not np.isclose(vlo, -vhi, rtol=1e-6, atol=1e-12):
                issues.append("BalHiOrd: native velocity bounds are symmetric.")
            info["native_limitations"] = issues
            result = (rows, info, notes)
        cache[key] = result
        self._balmer_highorder_cache = cache
        return result

    def to_pyqsofit(self, *, strict=True, compname="SHEAP", convert_balmer_highorder=True):
        """Return native qsopar line table (one Gaussian per physical row).

        strict=False permits documented approximations (zero initial velocity,
        symmetric velocity bounds, coupled vary flag). Exact native Gaussian
        fitting is available using fit_pyqsofit instead. Arbitrary affine ties
        and cross-type ties are never silently discarded.

        A BalHiOrd component is converted into Gaussian rows in the same
        emission-line complex by default. The positive relative scales are
        recovered from the original SHEAP template, not the data. Diagnostics
        and the native approximation limitations are in DataFrame.attrs.
        """
        import pandas as pd
        entries = self._line_refs()
        root_kinds = {}
        for _, kind, ref, _ in entries:
            if not self._fixed(ref, self.bounds):
                if root_kinds.setdefault(ref.root, kind) != kind:
                    raise ConversionError("Native qsopar cannot tie different parameter types.")
        groups = {"amplitude": {}, "velocity": {}, "width": {}}
        for line in self.lines:
            for kind, ref in (("amplitude",line.amplitude),("velocity",line.shift),("width",line.width)):
                if not self._fixed(ref, self.bounds):
                    groups[kind].setdefault(ref.root, []).append(ref)
        ids = {}
        for kind, rg in groups.items():
            ids[kind] = {root: j+1 for j, (root, refs) in enumerate((r, v) for r,v in rg.items() if len(v)>1)}
            for refs in rg.values():
                if len(refs)<2:
                    continue
                if kind == "amplitude":
                    if any(r.b != 0 or r.a <= 0 for r in refs):
                        raise ConversionError("qsopar amplitude ties require positive multiplicative ratios.")
                elif any(r != refs[0] for r in refs):
                    raise ConversionError(f"qsopar supports only equal {kind} ties.")
        rows, issues = [], []
        balmer_info, balmer_notes = [], []
        for line in self.lines:
            a,v,s = (line.amplitude,line.shift,line.width)
            a0, amin, amax = self._value_bounds(a,"amplitude")
            v0, vmin, vmax = self._value_bounds(v,"velocity")
            s0, smin, smax = self._value_bounds(s,"width")
            fixes = [self._fixed(r,self.bounds) for r in (a,v,s)]
            if any(fixes) and not all(fixes):
                # Native vary is common to all three. Fixed bounds are rejected,
                # since widening them would change the optimization problem.
                raise ConversionError("qsopar cannot express individually fixed parameters; use fit_pyqsofit.")
            if all(fixes):
                raise ConversionError("qsopar cannot safely represent fixed nonzero centers or equal bounds; use fit_pyqsofit.")
            if abs(v0)>1e-12:
                issues.append(f"{line.name}: native velocity seed is zero instead of {v0*self.c_kms:g} km/s.")
            if not np.isclose(vmin,-vmax,rtol=1e-6,atol=1e-12):
                issues.append(f"{line.name}: native shift bounds must be symmetric.")
            if not np.isfinite([amin, amax, vmin, vmax, smin, smax]).all():
                raise ConversionError("qsopar requires finite bounds.")
            rows.append(dict(lambda_=line.wavelength, compname=compname, minwav=self.wave_range[0],
                             maxwav=self.wave_range[1], linename=line.name, ngauss=1,
                             inisca=a0, minsca=amin, maxsca=amax, inisig=s0, minsig=smin, maxsig=smax,
                             voff=max(abs(vmin),abs(vmax)), vary=1,
                             vindex=ids["velocity"].get(v.root,0), windex=ids["width"].get(s.root,0),
                             findex=ids["amplitude"].get(a.root,0),
                             fvalue=a.a if a.root in ids["amplitude"] else 1.))
        if convert_balmer_highorder:
            for i, profile in enumerate(self.profiles):
                if profile.kind != "balmer_highorder":
                    continue
                additions, info, notes = self._balmer_highorder_gaussians(profile)
                from copy import deepcopy
                balmer_info.append(deepcopy(info))
                balmer_notes.extend(notes)
                issues.extend(info.get("native_limitations", []))
                ties = {key: max((r[key] for r in rows), default=0)+1
                        for key in ("vindex","windex","findex")}
                for row in additions:
                    rows.append(dict(row, compname=compname, minwav=self.wave_range[0],
                                     maxwav=self.wave_range[1], linename=f"{row['linename']}_p{i}", **ties))
        if issues:
            message = "Native qsopar limitations:\n" + "\n".join(issues)
            if strict:
                raise ConversionError(message + "\nUse fit_pyqsofit or strict=False.")
            warnings.warn(message, stacklevel=2)
        df = pd.DataFrame(rows).rename(columns={"lambda_":"lambda"})
        df.attrs["conversion_warnings"] = issues + balmer_notes
        df.attrs["balmer_highorder"] = balmer_info
        return df

    def write_qsopar(self, path, *, template, strict=True, overwrite=False, compname="SHEAP",
                     convert_balmer_highorder=True, _table=None):
        """Replace only HDU 1 in a valid PyQSOFit qsopar.fits template.

        Keeps continuum/Fe and output settings from that template untouched.
        Configure those explicitly when calling QSOFit.Fit.
        """
        from astropy.io import fits
        table = (self.to_pyqsofit(strict=strict, compname=compname,
                                 convert_balmer_highorder=convert_balmer_highorder) if _table is None else _table)
        path = Path(path)
        if path.resolve() == Path(template).resolve():
            raise ConversionError("Use a different destination; do not overwrite original qsopar template.")
        with fits.open(template, memmap=False) as hdul:
            if len(hdul) < 2 or not isinstance(hdul[1], fits.BinTableHDU):
                raise ConversionError("Expected line table in HDU 1 of qsopar template.")
            old = hdul[1]
            missing = set(old.columns.names) - set(table.columns)
            if missing:
                raise ConversionError(f"Unknown template line columns: {sorted(missing)}")
            # Preserve column order and use original schema, but do not truncate names.
            cols = []
            for col in old.columns:
                values = table[col.name].to_numpy()
                fmt = col.format
                if col.name in ("linename","compname"):
                    fmt = f"{max(len(str(x)) for x in values)}A"
                cols.append(fits.Column(name=col.name, format=fmt, unit=col.unit, array=values))
            new = fits.BinTableHDU.from_columns(cols, name=old.name)
            hdul[1] = new
            hdul.writeto(path, overwrite=overwrite)
        return path

    def _template_intrinsic_sigma(self, profile):
        """Read the intrinsic velocity dispersion from the actual SHEAP template."""
        meta = _get(profile.function, "template_info", {}) or {}
        cfg = _get(profile.line, "template_info", {}) or {}
        host_info = _get(_get(self, "_source_fitter"), "host_info", {}) or {}
        for d in (meta, cfg, _get(cfg, "data"), host_info if profile.kind == "host" else None):
            val = _get(d, "sigmatemplate")
            if val is not None:
                val = float(val)
                if np.isfinite(val) and val >= 0:
                    return val
        if profile.kind == "host":
            filename = _get(cfg, "filename", None)
            if filename in (None, "miles", "xsl"):
                from sheap.Profiles.profiles_templates import TEMPLATES_PATH
                filename = TEMPLATES_PATH / ("xsl_cube_log.npz" if filename == "xsl" else "miles_cube_log.npz")
            try:
                with np.load(filename, allow_pickle=False) as data:
                    val = float(data["sigmatemplate"])
                if np.isfinite(val) and val >= 0:
                    return val
            except (OSError, KeyError, ValueError) as exc:
                raise ConversionError(f"Cannot read intrinsic host dispersion from {filename!r}.") from exc
        raise ConversionError(f"Missing intrinsic dispersion for {profile.name!r}; do not guess the broadening.")

    def _template_columns(self, profile, wave, *, continuum_grid_size=31, balmer_grid_size=3):
        """Recover the selected SHEAP templates or sample its analytic shapes.

        Host columns come directly from the native NumPy design builder (one
        column per selected SSP), Fe II and BalHiOrd from the actual installed
        profile/template rather than a replacement library. Analytic continuum
        and Balmer continuum are sampled into linearly weighted shape grids,
        following AMARU v0.3's multi-template approach.
        """
        fn = profile.function
        local = self._full(self.initial_params)[profile.indices].copy()
        names = list(getattr(fn, "param_names", []))
        if len(names) != len(local):
            raise ConversionError(f"Missing parameter metadata for {profile.name!r}.")
        def model(p):
            f = getattr(fn, "numpy_model", None)
            if not callable(f):
                raise ConversionError(f"No NumPy evaluator for {profile.name!r}.")
            return _as_array(f(wave, p))
        def samples(j, n):
            ref = self.refs[profile.indices[j]]
            lo, hi = ref.bounds(self.bounds)
            if not np.isfinite([lo,hi]).all():
                raise ConversionError(f"Finite bounds required for continuum template grid: {names[j]}.")
            n=max(1,int(n))
            if n == 1 or lo==hi:
                return np.array([local[j]])
            return np.unique(np.r_[np.linspace(lo, hi, n), local[j]])
        if profile.kind in ("host", "feii", "balmer_highorder"):
            if names[:3] != ["logamp", "logFWHM", "vshift_kms"]:
                raise ConversionError(f"Unexpected template parameter order for {profile.name!r}: {names[:3]}")
            # Unit amplitude; negligible additional broadening; no Doppler shift.
            local[:3] = [0., -3., 0.]
            if profile.kind == "host":
                design = getattr(fn, "numpy_design_builder", None)
                if not callable(design):
                    raise ConversionError("Host lacks the SHEAP NumPy SSP design builder.")
                _, columns = design(wave, local)
                columns = _as_array(columns)
                if columns.shape != (len(wave), len(local)-3):
                    raise ConversionError("Host SSP design matrix does not match its parameter list.")
                return columns, names[3:]
            return model(local)[:,None], [profile.name]
        if profile.kind == "balmer_cont":
            if names != ["amplitude", "T_raw", "tau_raw", "v_raw"]:
                raise ConversionError(f"Unexpected Balmer continuum parameters: {names}")
            temp = samples(1, balmer_grid_size)
            tau = samples(2, balmer_grid_size)
            columns, labels = [], []
            for T in temp:
                for t in tau:
                    columns.append(model(np.array([1., T, t, 0.])))
                    labels.append(f"{profile.name}_Traw{T:.4g}_tauraw{t:.4g}")
            return np.column_stack(columns), labels
        # AMARU uses a set of power-law slopes as separate templates; sample the
        # actual SHEAP slope bounds instead of substituting AMARU's own bounds.
        amp = next((j for j,n in enumerate(names) if n.lower() in ("amplitude","amp","logamp","log_amplitude")), None)
        slope = next((j for j,n in enumerate(names) if "alpha" in n.lower() or n.lower() in ("slope","index")), None)
        if amp is not None and slope is not None and amp != slope:
            grid = samples(slope, continuum_grid_size)
            local[amp] = 0. if "log" in names[amp].lower() else 1.
            columns = []
            for a in grid:
                q=local.copy(); q[slope]=a
                columns.append(model(q))
            return np.column_stack(columns), [f"{profile.name}_slope{a:.4g}" for a in grid]
        # Linear/polynomial models can already expose their exact basis.
        design = getattr(fn, "numpy_design_builder", None)
        if callable(design):
            offset, columns = design(wave, local)
            columns = _as_array(columns)
            if columns.ndim == 2 and columns.shape[0] == len(wave) and columns.shape[1]:
                labels = list(getattr(fn,"linear_param_names", []))
                if len(labels) != columns.shape[1]:
                    labels = [f"{profile.name}_{i}" for i in range(columns.shape[1])]
                if np.any(_as_array(offset)):
                    columns = np.column_stack((columns,offset)); labels.append(f"{profile.name}_offset")
                return columns, labels
        if amp is not None:
            local[amp] = 0. if "log" in names[amp].lower() else 1.
        return model(local)[:,None], [profile.name]

    def _prepare_ppxf_data(self, wave, flux, error, good, *, rebin=True,
                           n_pixels=None, min_coverage=1., gap_factor=5.,
                           log_grid_tolerance_pixels=0.01):
        """Convert a flux-density spectrum to pixels uniform in ln(lambda).

        Integrate a piecewise-constant input flux density over the overlaps
        of the input/output wavelength bins. For independent input errors,
        propagate variance using squared overlap weights. A rebinned pixel is
        good only if its valid coverage meets min_coverage (default: 100%).
        No extrapolation, interpolation across gaps, or physical corrections.
        """
        t = perf_counter()
        # Retain invalid-flux pixels on their wavelength grid; their bin
        # coverage is excluded rather than bridging their locations.
        inside = (np.isfinite(wave) & (wave > 0)
                  & (wave >= self.wave_range[0]) & (wave <= self.wave_range[1]))
        original_indices = np.flatnonzero(inside)
        w, y, e, good = (np.asarray(x)[inside] for x in (wave, flux, error, good))
        good = np.asarray(good, dtype=bool)
        n = len(w)
        if n < 3 or np.count_nonzero(good) < 3:
            raise ConversionError("pPXF requires at least three valid wavelength pixels.")
        if np.any(np.diff(w) <= 0):
            raise ConversionError("Wavelengths must be strictly increasing and unique before log rebinning.")
        if n_pixels is None:
            n_out = n
        elif (isinstance(n_pixels, (bool, np.bool_)) or
              not isinstance(n_pixels, (int, np.integer)) or not 3 <= n_pixels <= n):
            raise ConversionError(f"n_pixels must be an integer in [3, {n}]; upsampling is disabled.")
        else:
            n_out = int(n_pixels)
        if not np.isfinite(min_coverage) or not 0 < min_coverage <= 1:
            raise ConversionError("min_coverage must be in (0, 1].")
        if gap_factor is not None and (not np.isfinite(gap_factor) or gap_factor <= 1):
            raise ConversionError("gap_factor must exceed 1, or be None.")
        if not np.isfinite(log_grid_tolerance_pixels) or log_grid_tolerance_pixels < 0:
            raise ConversionError("log_grid_tolerance_pixels must be finite and nonnegative.")
        lw = np.log(w)
        regular_lw = np.linspace(lw[0], lw[-1], n)
        dl = (lw[-1] - lw[0])/(n-1)
        deviation = float(np.max(np.abs(lw-regular_lw))/dl)
        info = dict(n_input_pixels=n, n_input_good=int(good.sum()),
                    n_pixels_before_window=len(wave), original_grid_error_pixels=deviation,
                    covariance_in_fit=False)
        if deviation <= log_grid_tolerance_pixels and n_out == n:
            # No second rebin on an already logarithmic grid (including
            # small wavelength-rounding errors in float32 SHEAP arrays).
            info.update(rebinned=False, n_output_pixels=n,
                        n_output_good=int(good.sum()), coverage=good.astype(float),
                        velscale=self.c_kms*dl, rebin_seconds=perf_counter()-t)
            return dict(wave=w.copy(),flux=y.copy(),error=e.copy(),mask=good.copy()), info
        if not rebin:
            raise ConversionError("pPXF requires a uniform log-wavelength grid. "
                                  "Use rebin=True (default) or get_ppxf_spectrum() for a shared grid.")

        # The input pixel edges are inferred from centers. For a regular
        # logarithmic input use geometric midpoints; otherwise use ordinary
        # wavelength midpoints, as appropriate for a flux-density spectrum.
        dw = np.diff(w)
        if deviation <= log_grid_tolerance_pixels:
            edges = np.exp(np.r_[lw[0]-.5*(lw[1]-lw[0]),
                                 .5*(lw[:-1]+lw[1:]), lw[-1]+.5*(lw[-1]-lw[-2])])
        else:
            edges = np.r_[w[0]-.5*dw[0], .5*(w[:-1]+w[1:]), w[-1]+.5*dw[-1]]
        left, right = edges[:-1].copy(), edges[1:].copy()
        # Do not invent flux coverage in large wavelength discontinuities.
        # Estimate the ordinary spacing locally using adjoining steps.
        typical = float(np.median(dw))
        gaps = np.diff(original_indices) > 1
        if gap_factor is not None:
            gaps |= dw > gap_factor*typical
        for i in np.flatnonzero(gaps):
            near_left = min(typical, dw[i-1]) if i > 0 else typical
            near_right = min(typical, dw[i+1]) if i+1 < len(dw) else typical
            right[i] = min(right[i], w[i]+.5*near_left)
            left[i+1] = max(left[i+1], w[i+1]-.5*near_right)
        # Limit the outer bins to the fitting window so output centers
        # remain valid when the same arrays are passed to another adapter.
        left[0] = max(left[0], self.wave_range[0])
        right[-1] = min(right[-1], self.wave_range[1])
        log_edges = np.linspace(np.log(left[0]), np.log(right[-1]), n_out+1)
        out_edges = np.exp(log_edges)
        out_edges[0], out_edges[-1] = left[0], right[-1]
        out_wave = np.exp(.5*(log_edges[:-1]+log_edges[1:]))
        widths = np.diff(out_edges)

        # Two-pointer sweep: O(n_input + n_output) work and memory.
        # No dense resampling/covariance matrix is constructed.
        area = np.zeros(n_out)
        variance = np.zeros(n_out)
        covered = np.zeros(n_out)
        i = j = 0
        while i < n and j < n_out:
            overlap = min(right[i],out_edges[j+1]) - max(left[i],out_edges[j])
            if overlap > 0 and good[i]:
                area[j] += overlap*y[i]
                variance[j] += (overlap*e[i])**2
                covered[j] += overlap
            if right[i] <= out_edges[j+1]:
                i += 1
            else:
                j += 1
        coverage = np.clip(covered/widths,0.,1.)
        valid = (coverage >= min_coverage-1e-8) & (covered > 0) & (variance > 0)
        # With full coverage this is the integral divided by the output
        # pixel width. If partial coverage is explicitly allowed, normalize
        # by valid overlap only, never by an assumed flux in missing regions.
        out_flux = np.divide(area, covered, out=np.full(n_out,np.nan), where=covered>0)
        out_error = np.divide(np.sqrt(variance), covered, out=np.full(n_out,np.nan), where=covered>0)
        valid &= np.isfinite(out_flux) & np.isfinite(out_error)
        if np.count_nonzero(valid) < 3:
            raise ConversionError("Fewer than three valid pixels after log rebinning. "
                                  "Check the input mask/coverage or choose fewer output pixels.")
        info.update(rebinned=True,n_output_pixels=n_out,n_output_good=int(valid.sum()),
                    coverage=coverage,output_edges=out_edges,
                    input_pixel_widths=right-left,n_detected_gaps=int(gaps.sum()),
                    velscale=self.c_kms*(log_edges[1]-log_edges[0]),
                    rebin_seconds=perf_counter()-t)
        return dict(wave=out_wave,flux=out_flux,error=out_error,mask=valid), info

    def get_ppxf_spectrum(self, wave=None, flux=None, error=None, *, index=None,
                          mask=None, n_pixels=None, min_coverage=1., gap_factor=5.,
                          log_grid_tolerance_pixels=0.01, return_info=False):
        """Return the solver-ready logarithmic spectrum, including the mask.

        Use the same dict as input to fit_scipy(), fit_pyqsofit() and fit_ppxf()
        for a common-grid benchmark. By default retain the number of pixels
        within the model window; n_pixels may request fewer, never more.
        If return_info=True, return (data, rebin_info). Independent input
        variances are propagated; the off-diagonal covariance introduced by
        rebinning is not included in the diagonal uncertainty vector.
        """
        w,y,e,good,_ = self._resolve_fit_data(wave,flux,error,index=index,mask=mask)
        data,info = self._prepare_ppxf_data(w,y,e,good,n_pixels=n_pixels,
                          min_coverage=min_coverage,gap_factor=gap_factor,
                          log_grid_tolerance_pixels=log_grid_tolerance_pixels)
        return (data,info) if return_info else data

    def to_ppxf(self, log_wave, *, allow_weight_approximation=False, pad_sigma=8,
                full_model=False, continuum_grid_size=31, balmer_grid_size=3,
                log_grid_tolerance_pixels=0.01):
        """AMARU v0.3-inspired joint pPXF matrix, with SHEAP profiles/templates.

        Gaussian gas groups retain their SHEAP ratios; template weights are
        optimized by pPXF. Host/Fe/Balmer-high-order use native SHEAP templates
        and an additional LOSVD; AGN/Balmer-continuum use shape grids.
        No corrections, rebinning of observations, or automatic model
        selection/rejection. All components use Gaussian (two-moment) LOSVDs.
        """
        self._require_log_gaussians()
        if not allow_weight_approximation:
            raise ConversionError("pPXF optimizes linear template weights, not SHEAP peak starts/bounds. Set allow_weight_approximation=True.")
        from ppxf.ppxf_util import gaussian
        original = _as_array(log_wave)
        if original.ndim != 1 or len(original)<3 or not np.isfinite(original).all() or np.any(np.diff(original)<=0):
            raise ConversionError("log_wave must be a finite increasing 1D natural-log wavelength array.")
        lw = np.linspace(original[0],original[-1],len(original))
        dl = float(lw[1]-lw[0])
        max_grid_error = float(np.max(np.abs(original-lw))/dl)
        if max_grid_error > log_grid_tolerance_pixels:
            raise ConversionError("pPXF requires a uniform log-wavelength grid. Use fit_ppxf() to rebin automatically or get_ppxf_spectrum() for a shared grid.")
        velscale=self.c_kms*dl
        notes=["pPXF fits linear weights, not SHEAP amplitude seeds/finite bounds; native FFT convolution differs from point-sampled Gaussian evaluation."]
        if max_grid_error > 1e-6:
            notes.append(f"Grid metadata snapped to uniform log wavelength (max {max_grid_error:.4g} pixel); observed flux/error were not resampled.")
        kin=[]
        amp_groups={}
        for line in self.lines:
            if line.amplitude.b != 0 or line.amplitude.a <= 0:
                raise ConversionError("pPXF requires positive proportional line ratios.")
            if self._fixed(line.amplitude,self.bounds):
                raise ConversionError("Fixed peak amplitudes are not supported by pPXF.")
            if line.amplitude.bounds(self.bounds)[0]<0:
                raise ConversionError("Negative gas-weight bounds are not supported.")
            pair=(line.shift,line.width)
            if pair not in kin:
                kin.append(pair)
            amp_groups.setdefault(line.amplitude.root,[]).append(line)
        for lines in amp_groups.values():
            if any((x.shift,x.width)!=(lines[0].shift,lines[0].width) for x in lines):
                raise ConversionError("A peak-ratio tie spans different kinematics; pPXF integrated weights cannot represent it.")
        start,bounds,fixed,tied,moments=[],[],[],[],[]
        maps=[{},{}]
        max_extent=0.
        def add_kin(v, sig, fix, refs=(None,None), transforms=("logv","gas_sigma")):
            nonlocal max_extent
            v0,vlo,vhi=map(float,v); s0,slo,shi=map(float,sig)
            if not np.isfinite([v0,vlo,vhi,s0,slo,shi]).all() or slo<=0:
                raise ConversionError("pPXF requires finite kinematic bounds and positive sigma.")
            if not (vlo<=v0<=vhi and slo<=s0<=shi):
                raise ConversionError("pPXF kinematics start outside bounds.")
            i=len(start)
            # pPXF's solvers require strictly ordered bounds even on fixed params.
            b=[]
            flags=list(fix)
            for j,(value,lo,hi) in enumerate(((v0,vlo,vhi),(s0,slo,shi))):
                if lo==hi:
                    flags[j]=True
                    eps=max(1e-8,abs(value)*1e-8)
                    lo,hi=value-eps,value+eps
                    if j==1:
                        lo=max(lo,value*0.5)
                b.append([lo,hi])
            ties=["",""]
            for j,ref in enumerate(refs):
                if ref is None or flags[j]:
                    continue
                if ref.root in maps[j]:
                    k,prev,transform=maps[j][ref.root]
                    if prev==ref and transform==transforms[j]:
                        ties[j]=f"p[{2*k+j}]"
                    elif transforms[j]=="gas_sigma" and transform=="gas_sigma" or transforms[j]=="logv" and transform=="logv" and i<len(kin):
                        raise ConversionError("pPXF supports equal, not arbitrary affine gas kinematic ties.")
                    else:
                        notes.append(f"Kinematic tie on root {ref.root} cannot be represented after template broadening conversion; fitted separately.")
                else:
                    maps[j][ref.root]=(i,ref,transforms[j])
            start.append([v0,s0]); bounds.append(b); fixed.append(flags); tied.append(ties)
            moments.append(-2 if all(flags) else 2)
            max_extent=max(max_extent,max(abs(vlo),abs(vhi))+pad_sigma*shi)
            return i
        for v,s in kin:
            vv=np.array(self._value_bounds(v,"velocity"))*self.c_kms
            ss=np.array(self._value_bounds(s,"width"))*self.c_kms
            add_kin(vv,ss,[self._fixed(v,self.bounds),self._fixed(s,self.bounds)],(v,s))
        # Reserve independent kinematics for each enabled non-line component.
        nonline=[]
        floor=max(1e-3,velscale/10000)
        def vals(ref, transform):
            lo,hi=ref.bounds(self.bounds)
            return tuple(float(transform(x)) for x in (ref.value(self.initial_params),lo,hi))
        if full_model:
            for profile in self.profiles:
                if profile.kind=="line":
                    continue
                refs=[self.refs[j] for j in profile.indices]
                if profile.kind in ("host","feii","balmer_highorder"):
                    if len(refs)<3:
                        raise ConversionError(f"Missing template kinematics for {profile.name}.")
                    intrinsic=self._template_intrinsic_sigma(profile)
                    width,shift=refs[1],refs[2]
                    def sig(x):
                        total=10.**x/2.355
                        # SHEAP softplus quadrature subtraction of template resolution.
                        return max(floor,np.sqrt(10.*np.logaddexp(0.,(total**2-intrinsic**2)/10.)+1e-12))
                    if profile.kind=="host":
                        vel=lambda x:x
                        vt="logv"
                    else:
                        vel=lambda x:self.c_kms*np.log1p(x/self.c_kms)
                        vt="classical_to_logv"
                    idx=add_kin(vals(shift,vel),vals(width,sig),
                                [self._fixed(shift,self.bounds),self._fixed(width,self.bounds)],
                                (shift,width),(vt,("intrinsic_sigma",intrinsic)))
                    notes.append(f"{profile.name}: additional LOSVD sigma after intrinsic {intrinsic:.4g} km/s; convolution/edge handling may differ from SHEAP.")
                elif profile.kind=="balmer_cont":
                    shift=refs[3]
                    vel=lambda x:self.c_kms*np.log1p(3000.*np.tanh(x)/self.c_kms)
                    idx=add_kin(vals(shift,vel),(floor,floor,floor),
                                [self._fixed(shift,self.bounds),True],
                                (shift,None),("balmer_raw_velocity","fixed"))
                    notes.append("Balmer continuum: a linear grid in SHEAP T_raw/tau_raw, not a single independently optimized temperature and optical depth.")
                else:
                    idx=add_kin((0.,0.,0.),(floor,floor,floor),[True,True])
                    notes.append(f"{profile.name}: linear continuum template basis/grid, not the original nonlinear continuum parameterization.")
                nonline.append((profile,idx))
        pad=int(np.ceil(max_extent/velscale))+5
        lt=lw[0]+np.arange(-pad,len(lw)+pad)*dl
        template_wave=np.exp(lt)
        centers=np.array([line.wavelength for line in self.lines])
        if np.any(np.log(centers)<lt[0]) or np.any(np.log(centers)>lt[-1]):
            raise ConversionError("Emission center outside padded template grid.")
        base=np.asarray(gaussian(lt,centers,0,pixel=False))
        if base.ndim==1:
            base=base[:,None]
        templates,component,gas_names,template_names,template_kinds=[],[],[],[],[]
        name_to_idx={line.name:i for i,line in enumerate(self.lines)}
        for lines in amp_groups.values():
            master=max(lines,key=lambda x:x.amplitude.a)
            column=sum((line.amplitude.a/master.amplitude.a)*base[:,name_to_idx[line.name]] for line in lines)
            templates.append(column)
            component.append(kin.index((master.shift,master.width)))
            name="+".join(x.name for x in lines)
            gas_names.append(name); template_names.append(name); template_kinds.append("line")
        # Concatenate SSP, Balmer, Fe II and AGN matrices as in AMARU, while
        # retaining the actual SHEAP component list rather than AMARU model IDs.
        for profile,idx in nonline:
            columns,names=self._template_columns(profile,template_wave,
                                continuum_grid_size=continuum_grid_size,balmer_grid_size=balmer_grid_size)
            if columns.shape!=(len(lt),len(names)) or not np.isfinite(columns).all():
                raise ConversionError(f"Invalid template matrix for {profile.name}.")
            for j,name in enumerate(names):
                col=columns[:,j]; scale=np.max(np.abs(col))
                if scale<=0:
                    continue
                templates.append(col/scale)
                component.append(idx); template_names.append(name); template_kinds.append(profile.kind)
            if idx not in component:
                raise ConversionError(f"{profile.name} has no nonzero templates on this wavelength grid.")
        # AMARU uses a column-stacked design matrix plus component and tied
        # arrays. Here no extra reddening, polynomials, or clipping are used.
        warnings.warn(" ".join(dict.fromkeys(notes)),stacklevel=2)
        ncomp=len(start)
        return dict(templates=np.column_stack(templates),velscale=velscale,
                    start=start[0] if ncomp==1 else start,
                    component=np.asarray(component),
                    gas_component=np.asarray([x=="line" for x in template_kinds]),
                    gas_names=gas_names,moments=moments[0] if ncomp==1 else moments,
                    bounds=bounds[0] if ncomp==1 else bounds,
                    fixed=fixed[0] if ncomp==1 else fixed,tied=tied[0] if ncomp==1 else tied,
                    degree=-1,mdegree=0,lam=np.exp(lw),lam_temp=template_wave,
                    conversion_warnings=list(dict.fromkeys(notes)),
                    template_names=template_names,template_kinds=template_kinds)

    def fit_ppxf(self, wave=None, flux=None, error=None, *, index=None, mask=None,
                 full_model=None, allow_weight_approximation=None,
                 continuum_grid_size=31, balmer_grid_size=3, rebin=True,
                 n_pixels=None, min_coverage=1., gap_factor=5.,
                 log_grid_tolerance_pixels=0.01, **kwargs):
        """Fit a pre-corrected SHEAP spectrum using native pPXF.

        Automatically convert to a logarithmic grid when necessary. This
        uses flux-conserving bin overlaps, propagated diagonal uncertainties
        and the original bad-pixel mask. No upsampling or frame/flux corrections.
        Set rebin=False for a strict common-grid comparison.

        Index-only calls default to full AMARU-style template fitting and
        explicitly report all approximation warnings. Manual arrays preserve
        the preceding line-only default and require allow_weight_approximation.
        """
        total_start = perf_counter()
        w,y,e,good,automatic=self._resolve_fit_data(wave,flux,error,index=index,mask=mask)
        from ppxf.ppxf import ppxf
        full_model=automatic if full_model is None else bool(full_model)
        allow_weight_approximation=automatic if allow_weight_approximation is None else allow_weight_approximation
        data,rebin_info = self._prepare_ppxf_data(w,y,e,good,rebin=rebin,
                              n_pixels=n_pixels,min_coverage=min_coverage,gap_factor=gap_factor,
                              log_grid_tolerance_pixels=log_grid_tolerance_pixels)
        w,y,e,good = (data[k] for k in ("wave","flux","error","mask"))
        cfg=self.to_ppxf(np.log(w),allow_weight_approximation=allow_weight_approximation,
                         full_model=full_model,continuum_grid_size=continuum_grid_size,
                         balmer_grid_size=balmer_grid_size,
                         log_grid_tolerance_pixels=log_grid_tolerance_pixels)
        notes=cfg.pop("conversion_warnings")
        if rebin_info["rebinned"]:
            note = ("Spectrum logarithmically rebinned with flux-density bin overlaps; "
                    "diagonal variances propagated, off-diagonal covariance not included. "
                    "Use get_ppxf_spectrum() for identical inputs to all solvers.")
            notes.append(note)
            warnings.warn(note,stacklevel=2)
        names=cfg.pop("template_names"); kinds=cfg.pop("template_kinds")
        cfg["goodpixels"]=np.flatnonzero(good)
        cfg["quiet"]=True
        cfg["clean"]=False
        y=np.where(good,y,0.)
        e=np.where(good,e,np.median(e[good]))
        forbidden=set(kwargs)&(set(cfg)|{"reddening","gas_reddening","dust","mask"})
        if forbidden:
            raise ConversionError(f"Cannot override shared data/kinematics/correction settings: {forbidden}")
        t=perf_counter()
        pp=ppxf(galaxy=y,noise=e,**cfg,**kwargs)
        elapsed=perf_counter()-t
        return dict(result=pp,model=pp.bestfit,wave=w,flux=data["flux"],error=data["error"],goodpixels=good,
                    rebinned=rebin_info["rebinned"],rebin_info=rebin_info,
                    rebin_seconds=rebin_info["rebin_seconds"],velscale=cfg["velscale"],
                    n_pixels=len(w),n_good_pixels=int(good.sum()),
                    chi2=float(np.sum(((pp.bestfit[good]-y[good])/e[good])**2)),
                    seconds=elapsed,total_seconds=perf_counter()-total_start,success=bool(pp.status>0),
                    mode="amaru-v0.3-style-ppxf" if full_model else "native-ppxf-lines",
                    template_names=names,template_kinds=kinds,conversion_warnings=notes)
