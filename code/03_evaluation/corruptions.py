"""Synthetic acquisition-shift corruptions for the robustness stress test.

Takes a case's 4 MRI modalities and degrades image QUALITY in realistic, MRI-specific ways at graded
severity, WITHOUT touching the anatomy, so the ground-truth segmentation stays valid. Feeding the corrupted
images through the trained model (inference) then shows how performance and uncertainty respond as quality
drops. This is the controllable stand-in for the missing GoAT cohort labels (see glossary: "Robustness and
synthetic distribution shift").

Corruptions (index 0 = clean no-op; higher = stronger, capped at realistic QC-passing degradation):
  noise : additive Gaussian noise inside the brain (sigma as a fraction of the brain intensity std)
  bias  : smooth low-frequency multiplicative bias field (RF-coil-style intensity shading)
  blur  : Gaussian blur (simulates coarser resolution / thicker slices)
  gamma : intensity gamma remap (a different contrast / protocol); kept mild only

All operate on the brain (nonzero) voxels and keep the skull-stripped background at exactly 0. Deterministic
given `seed`. Input/output are float32 arrays of shape (4, X, Y, Z) = the 4 stacked modalities.

Self-test:  python corruptions.py
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

CORRUPTIONS = ("noise", "bias", "blur", "gamma")

# Severity presets; index 0 = clean, then light/moderate/severe.
# Capped at REALISTIC, QC-passing degradation (per manual review of the previews): the test is
# generalization to plausible scanner/protocol/SNR variation, not to images no clinician would read.
# So blur tops out where boundaries are soft-but-visible, and gamma is kept mild only (a global
# intensity remap is also largely undone by nnU-Net's per-case z-normalisation).
SEVERITY = {
    "noise": [0.0, 0.05, 0.10, 0.20],   # sigma as a fraction of each channel's brain std
    "bias":  [0.0, 0.3, 0.5, 0.8],      # peak fractional intensity swing of the multiplicative field
    "blur":  [0.0, 0.5, 0.75, 1.0],     # Gaussian sigma in voxels; capped at 1.0 = radiologist's readable limit
    "gamma": [1.0, 0.8, 1.25],          # mild only: gentle brighten / darken (dropped 1.5, 2.0)
}


def brain_mask(vol4: np.ndarray) -> np.ndarray:
    """Brain = any modality nonzero (GoAT images are skull-stripped; background is exactly 0)."""
    return np.any(vol4 != 0, axis=0)


def _noise(vol4, mask, sigma_frac, rng):
    out = vol4.astype(np.float32).copy()
    for c in range(out.shape[0]):
        std = float(out[c][mask].std()) or 1.0
        noise = rng.normal(0.0, sigma_frac * std, size=out[c].shape).astype(np.float32)
        out[c][mask] += noise[mask]
    return out


def _bias(vol4, mask, amp, rng):
    # a smooth, low-frequency multiplicative field: white noise heavily blurred, rescaled to ~[1-amp, 1+amp]
    shape = vol4.shape[1:]
    field = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    field = gaussian_filter(field, sigma=[s / 4.0 for s in shape])
    field -= field.mean()
    field /= (np.abs(field).max() or 1.0)
    field = 1.0 + amp * field
    out = vol4.astype(np.float32).copy()
    for c in range(out.shape[0]):
        out[c][mask] = out[c][mask] * field[mask]
    return out


def _blur(vol4, mask, sigma, rng):
    out = vol4.astype(np.float32).copy()
    for c in range(out.shape[0]):
        out[c] = gaussian_filter(out[c], sigma=sigma)
    out[:, ~mask] = 0.0                  # keep the skull-stripped background zero
    return out


def _gamma(vol4, mask, gamma, rng):
    out = vol4.astype(np.float32).copy()
    for c in range(out.shape[0]):
        v = out[c][mask]
        lo, hi = float(v.min()), float(v.max())
        if hi > lo:
            n = (v - lo) / (hi - lo)
            out[c][mask] = (n ** gamma) * (hi - lo) + lo
    return out


_FUNC = {"noise": _noise, "bias": _bias, "blur": _blur, "gamma": _gamma}


def corrupt(vol4: np.ndarray, corruption: str, level: int, seed: int = 0) -> np.ndarray:
    """Apply one corruption at a severity level. level 0 = clean copy. vol4: (4, X, Y, Z)."""
    if corruption not in _FUNC:
        raise ValueError(f"unknown corruption {corruption!r}; choose from {CORRUPTIONS}")
    if not 0 <= level < len(SEVERITY[corruption]):
        raise ValueError(f"level {level} out of range for {corruption}")
    if level == 0:
        return vol4.astype(np.float32).copy()
    rng = np.random.default_rng(seed)
    return _FUNC[corruption](vol4, brain_mask(vol4), SEVERITY[corruption][level], rng)


# --------------------------- self-test (a synthetic phantom) ---------------------------
def _selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok = ok and cond
        print(f"  [{'OK' if cond else 'FAIL'}] {name}")

    rng = np.random.default_rng(0)
    # 4-channel phantom: a brain sphere with an intensity gradient (so gamma has mid-tones to act on),
    # plus a bright "tumour" cube; background 0
    X = np.zeros((4, 40, 40, 40), np.float32)
    zz, yy, xx = np.mgrid[0:40, 0:40, 0:40]
    sphere = ((xx - 20) ** 2 + (yy - 20) ** 2 + (zz - 20) ** 2) < 15 ** 2
    grad = xx.astype(np.float32) / 40.0                    # 0..1 across the volume -> intermediate values
    for c in range(4):
        X[c][sphere] = (100 + 10 * c) + 150.0 * grad[sphere]
    X[:, 16:24, 16:24, 16:24] = 300.0      # a bright "tumour" cube
    mask = brain_mask(X)
    bg = ~mask

    for corr in CORRUPTIONS:
        clean = corrupt(X, corr, 0)
        check(f"{corr}: level 0 is a no-op", np.allclose(clean, X))
        prev = 0.0
        for lvl in range(1, len(SEVERITY[corr])):     # per-corruption level count (gamma is mild-only)
            y = corrupt(X, corr, lvl, seed=0)
            check(f"{corr} L{lvl}: shape preserved", y.shape == X.shape)
            check(f"{corr} L{lvl}: background stays 0", np.all(y[:, bg] == 0))
            diff = float(np.abs(y[:, mask] - X[:, mask]).mean())
            check(f"{corr} L{lvl}: changes the brain (mean |diff| {diff:.2f} > 0)", diff > 0)
            if corr in ("noise", "bias", "blur"):     # these should grow with severity
                check(f"{corr} L{lvl}: stronger than L{lvl-1}", diff > prev)
            prev = diff
        # determinism
        check(f"{corr}: deterministic given seed", np.allclose(corrupt(X, corr, 2, seed=1),
                                                               corrupt(X, corr, 2, seed=1)))

    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    _selftest()
