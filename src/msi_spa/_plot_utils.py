"""Pure helper functions for the spectrum plot (no Qt/napari imports)."""
import json

import numpy as np


def zoom_limits(xlim, xdata, factor, bounds):
    """
    New x-limits after zooming around xdata.

    Parameters
    ----------
    xlim : (float, float)
        current (low, high) limits
    xdata : float
        m/z under the cursor; stays at the same relative screen position
    factor : float
        < 1 zooms in, > 1 zooms out
    bounds : (float, float)
        (low, high) of the data; the result never exceeds it
    """
    low, high = xlim
    b_low, b_high = bounds
    new_low = xdata - (xdata - low) * factor
    new_high = xdata + (high - xdata) * factor
    if new_high - new_low >= b_high - b_low:
        return b_low, b_high
    # shift (not shrink) the window back inside the data range
    if new_low < b_low:
        new_high += b_low - new_low
        new_low = b_low
    if new_high > b_high:
        new_low -= new_high - b_high
        new_high = b_high
    return new_low, new_high


def ppm_to_da(mz, ppm):
    """Convert a tolerance in ppm to Da at the given m/z."""
    return abs(mz) * ppm * 1e-6


def visible_ymax(mz, intensities, xlim):
    """Largest intensity within xlim (0.0 if no points are visible)."""
    mask = (mz >= xlim[0]) & (mz <= xlim[1])
    if not np.any(mask):
        return 0.0
    return float(np.max(intensities[mask]))


def spectrum_type_from_metadata(metadata):
    """
    Read the declared spectrum type from imzML metadata.

    Returns 'centroid', 'profile' or None when it is not declared.
    Uses the PSI-MS terms MS:1000127 (centroid) / MS:1000128 (profile).
    """
    text = json.dumps(metadata, default=str).lower()
    centroid = "centroid spectrum" in text or "ms:1000127" in text
    profile = "profile spectrum" in text or "ms:1000128" in text
    if centroid and not profile:
        return "centroid"
    if profile and not centroid:
        return "profile"
    return None


def y_limits(intensities, pad=0.05):
    """
    y-axis limits for a spectrum: start at 0 (or at the minimum if the data
    has negative values) and leave `pad` headroom above the maximum.
    Falls back to (0, 1) for empty or all-zero data.
    """
    values = np.asarray(intensities, dtype=float)
    if values.size == 0:
        return 0.0, 1.0
    low = min(0.0, float(np.min(values)))
    high = float(np.max(values))
    if high <= 0.0:
        return low, 1.0
    return low, high * (1.0 + pad)


SYNC_WINDOW = 5.0  # Da shown in the spectrum when an ion image layer is chosen


def layer_mz(metadata, step=0):
    """
    m/z represented by a napari image layer, from its metadata.

    A layer made for one ion has metadata {"mz": value}; a stack of ions has
    {"mz_list": [...]} and `step` selects the current slice. Returns None
    for layers that are not ion images (ROI, colorbar, ...).
    """
    if not metadata:
        return None
    mz = metadata.get("mz")
    if mz is not None:
        return float(mz)
    values = metadata.get("mz_list")
    if values is not None and 0 <= step < len(values):
        return float(values[step])
    return None


def zoom_window(mz, width, bounds):
    """(low, high) of `width` centred on mz, shifted to stay inside bounds."""
    b_low, b_high = bounds
    if width >= b_high - b_low:
        return b_low, b_high
    low, high = mz - width / 2, mz + width / 2
    if low < b_low:
        low, high = b_low, b_low + width
    if high > b_high:
        low, high = b_high - width, b_high
    return low, high


def acquired_range(spectra):
    """(min, max) m/z over all spectra; None if there is no data."""
    mz_flat = getattr(spectra, "mz", None)
    if mz_flat is not None and getattr(spectra, "length", None) is not None:
        if mz_flat.size == 0:
            return None
        return float(mz_flat.min()), float(mz_flat.max())
    lows = [float(np.min(s[0])) for s in spectra if len(s[0])]
    highs = [float(np.max(s[0])) for s in spectra if len(s[0])]
    if not lows:
        return None
    return min(lows), max(highs)


def in_range(mz, rng, margin=0.0):
    """True if mz lies within rng (low, high), widened by margin."""
    if rng is None:
        return False
    return rng[0] - margin <= mz <= rng[1] + margin


def nearest_pixel(coordinates, x, y):
    """Index of the pixel closest to (x, y); coordinates are (x, y, z)."""
    xs = np.array([c[0] for c in coordinates], dtype=float)
    ys = np.array([c[1] for c in coordinates], dtype=float)
    return int(np.argmin((xs - x) ** 2 + (ys - y) ** 2))
