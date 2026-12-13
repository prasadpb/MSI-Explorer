import time
from ._mean_spectrum import mean_spectrum
from napari.qt.threading import thread_worker
from qtpy.QtWidgets import QApplication
from qtpy.QtCore import Qt

# Copyright © Peter Lampen, ISAS Dortmund, 2023
# (17.05.2023)


@thread_worker
def get_true_mean_spec(maldi_ms):
    """
    Calculation of the true mean spectrum (per-pixel mean) of all spectra of an .ibd file

    Parameter
    ---------
    maldi_ms : object of the class Maldi_MS
        the object contains spectra, coordinates and metadata

    Returns
    -------
    list
        a list containing two 1D numpy arrays with m/z and the intensities
        of the mean spectrum
    """

    start_time = time.time()  # start time
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

    spectra = maldi_ms.get_all_spectra()
    mz, mean, n_used = mean_spectrum(spectra)
    result = [mz, mean]

    stop_time = time.time()
    print(f"run time: {round(stop_time - start_time, 2)} seconds")
    print(f"mean over {n_used} pixels, {len(mz)} m/z values")
    print(f"m/z = {mz.min()} - {mz.max()}")
    print(f"intensity = {mean.min()} - {mean.max():.4g}")

    QApplication.restoreOverrideCursor()
    return result
