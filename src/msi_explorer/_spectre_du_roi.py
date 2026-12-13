import time

from napari.qt.threading import thread_worker
from qtpy.QtWidgets import QApplication
from qtpy.QtCore import Qt

from ._mean_spectrum import mean_spectrum

# Copyright © Peter Lampen, ISAS Dortmund, 2023
# (04.07.2023)


@thread_worker
def spectre_du_roi(maldi_ms, roi):
    """
    Calculation of the mean spectrum for a region of interest (ROI)

    Parameter
    ---------
    maldi_ms : object of the class Maldi_MS
        the object contains spectra, coordinates and metadata
    roi: list of tuples
        a list of tuples containing coordinates [(y1, x1), (y2, x2), ...]

    Returns
    -------
    list
        a list containing two 1D numpy arrays with m/z and intensities
        of the mean spectrum
    """

    start_time = time.time()  # start time
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

    index = []  # Find the numbers of the spectra in the ROI
    for coord in roi:
        (y, x) = coord
        i = maldi_ms.get_index(y, x)
        if i >= 0:
            index.append(i)
    index.sort()

    if len(index) == 0:  # Is any spectrum in the ROI?
        raise ValueError("The ROI is empty")

    spectra = maldi_ms.get_all_spectra()
    mz, mean, n_used = mean_spectrum(spectra, index)
    result = [mz, mean]

    stop_time = time.time()
    print(f"run time: {round(stop_time - start_time, 2)} seconds")
    print(f"mean over {n_used} pixels, {len(mz)} m/z values")
    print(f"m/z = {mz.min()} - {mz.max()}")
    print(f"intensity = {mean.min()} - {mean.max():.3g}")

    QApplication.restoreOverrideCursor()
    return result
