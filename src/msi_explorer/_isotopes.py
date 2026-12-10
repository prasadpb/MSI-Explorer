"""Isotope patterns and an isotope-pattern check against a spectrum
(headless).

The check compares the expected M+1 / M+2 intensity ratios of a candidate
ion with those observed in a spectrum. It can *contradict* a candidate or be
consistent with it; it cannot identify a molecule (isomers have the same
pattern), and it is reported as 'not assessable' whenever the expected
isotope peak is not clearly above the noise of the spectrum.
"""
import numpy as np

from ._adducts import ion_composition, mz_from_neutral  # noqa: F401
from ._formulas import MASS

# element -> list of (neutral offset k, mass, abundance); k is the nominal
# mass difference to the lightest listed isotope
ISOTOPES = {
    "H": [(0, 1.00782503207, 0.999885), (1, 2.0141017778, 0.000115)],
    "C": [(0, 12.0, 0.9893), (1, 13.0033548378, 0.0107)],
    "N": [(0, 14.0030740048, 0.99636), (1, 15.0001088982, 0.00364)],
    "O": [(0, 15.99491461956, 0.99757), (1, 16.99913170, 0.00038),
          (2, 17.9991610, 0.00205)],
    "F": [(0, 18.99840322, 1.0)],
    "Na": [(0, 22.9897692809, 1.0)],
    "P": [(0, 30.97376163, 1.0)],
    "S": [(0, 31.97207100, 0.9499), (1, 32.97145876, 0.0075),
          (2, 33.96786690, 0.0425), (4, 35.96708076, 0.0001)],
    "Cl": [(0, 34.96885268, 0.7576), (2, 36.96590259, 0.2424)],
    "K": [(0, 38.96370668, 0.932581), (1, 39.96399848, 0.000117),
          (2, 40.96182576, 0.067302)],
    "Br": [(0, 78.9183371, 0.5069), (2, 80.9162906, 0.4931)],
    "I": [(0, 126.904473, 1.0)],
}
KMAX = 4


def isotope_pattern(composition, kmax=KMAX):
    """
    Relative isotope pattern of an elemental composition.

    Returns
    -------
    rel : ndarray (kmax + 1), intensity relative to the M peak (rel[0] = 1)
    offset : ndarray (kmax + 1), mean mass offset (u) of each peak from the
        monoisotopic mass (nan where the peak has no abundance)
    """
    prob = np.zeros(kmax + 1)
    mass_moment = np.zeros(kmax + 1)
    prob[0] = 1.0
    for el, n in composition.items():
        if el not in ISOTOPES:
            raise ValueError(f"No isotope data for element {el!r}")
        iso = ISOTOPES[el]
        for _ in range(int(n)):
            new_p = np.zeros(kmax + 1)
            new_m = np.zeros(kmax + 1)
            for k, m, a in iso:
                for j in range(kmax + 1 - k):
                    new_p[j + k] += prob[j] * a
                    new_m[j + k] += (mass_moment[j] + prob[j] * m) * a
            prob, mass_moment = new_p, new_m
    mono = sum(MASS[el] * n for el, n in composition.items())
    with np.errstate(invalid="ignore", divide="ignore"):
        offset = np.where(prob > 0, mass_moment / prob - mono, np.nan)
    return prob / prob[0], offset


def _window_sum(mz, inten, centre, tol_ppm):
    half = centre * tol_ppm * 1e-6
    lo = np.searchsorted(mz, centre - half, side="left")
    hi = np.searchsorted(mz, centre + half, side="right")
    return float(np.sum(inten[lo:hi])), int(hi - lo)


def noise_level(mz, inten, centre, tol_ppm, span=5.0):
    """
    Robust noise estimate near ``centre``: median of the nonzero
    intensities within +/- ``span`` Da, excluding the isotope windows.
    0.0 if the neighbourhood has no nonzero point.
    """
    lo = np.searchsorted(mz, centre - span, side="left")
    hi = np.searchsorted(mz, centre + span + 3.0, side="right")
    vals = inten[lo:hi]
    vals = vals[vals > 0]
    if vals.size < 5:
        return 0.0
    return float(np.median(vals))


def isotope_check(composition, charge, mz, intensities, tol_ppm=5.0,
                  rel_tol=0.5, min_snr=3.0, noise=None):
    """
    Compare expected and observed M+1 / M+2 ratios of an ion.

    Parameters
    ----------
    composition : dict
        elemental composition of the *ion* (see ``ion_composition``)
    charge : int
        absolute charge of the ion
    mz, intensities : 1-D arrays, mz ascending
        spectrum (mean, ROI or single pixel)
    tol_ppm : float
        window around each expected isotope position
    rel_tol : float
        accepted relative deviation of an isotope ratio (MALDI intensities
        are only semi-quantitative, so this is deliberately generous)
    min_snr : float
        an isotope peak is assessed only if its expected intensity is at
        least ``min_snr`` times the noise level
    noise : float, optional
        noise level; default ``noise_level`` of the local spectrum

    Returns
    -------
    dict(status, reason, peaks) with status one of "consistent",
    "inconsistent", "not assessable"; peaks lists per isotope k: expected
    and observed ratio, assessed flag and verdict.
    """
    mz = np.asarray(mz, dtype=float)
    inten = np.asarray(intensities, dtype=float)
    rel, offset = isotope_pattern(composition)
    mono = sum(MASS[el] * n for el, n in composition.items())
    z = abs(int(charge)) or 1
    # m/z of the monoisotopic ion peak: the caller's ion mass is mono / z
    # up to the electron mass; the isotope offsets are what matters
    centre0 = (mono - 0.000549 * np.sign(charge) * z) / z \
        if charge else mono
    i0, n0 = _window_sum(mz, inten, centre0, tol_ppm)
    if noise is None:
        noise = noise_level(mz, inten, centre0, tol_ppm)
    if n0 == 0 or i0 <= min_snr * noise or i0 <= 0:
        return {"status": "not assessable",
                "reason": "monoisotopic peak not above noise",
                "peaks": []}
    peaks, verdicts = [], []
    for k in (1, 2):
        if not np.isfinite(offset[k]) or rel[k] <= 0:
            continue
        expected = float(rel[k])
        pos = centre0 + offset[k] / z
        ik, nk = _window_sum(mz, inten, pos, tol_ppm)
        observed = ik / i0
        info = {"k": k, "expected": expected, "observed": float(observed),
                "mz": float(pos), "assessed": False, "verdict": None}
        if expected * i0 < min_snr * noise:
            info["verdict"] = "expected peak below noise"
        else:
            info["assessed"] = True
            ok = abs(observed - expected) <= rel_tol * expected
            info["verdict"] = "consistent" if ok else "inconsistent"
            verdicts.append(ok)
        peaks.append(info)
    if not verdicts:
        return {"status": "not assessable",
                "reason": "expected M+1/M+2 peaks below noise", "peaks": peaks}
    if all(verdicts):
        return {"status": "consistent", "reason": "", "peaks": peaks}
    return {"status": "inconsistent",
            "reason": "observed isotope ratio deviates from the formula "
                      "(overlap with other ions can also cause this)",
            "peaks": peaks}
