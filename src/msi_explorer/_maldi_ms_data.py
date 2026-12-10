"""
Module for the definition of the class Maldi_MS

Imports
-------
copy, numpy, scipy, matplotlib.pyplot, json, os, pyimzml.ImzMLParser, time,
numba

Exports
-------
Maldi_MS
"""

# Copyright © Peter Lampen, ISAS Dortmund, 2023, 2024
# (07.02.2023)

import copy
import warnings
import numpy as np
from scipy import integrate
import matplotlib.pyplot as plt
import json
import os
from pyimzml.ImzMLParser import ImzMLParser, getionimage, _bisect_spectrum
import time
from numba import jit
from ._plot_utils import acquired_range, spectrum_type_from_metadata
from ._peakstore import (BulkReadUnsupported, PeakStore, normalized,
                         store_from_parser, window_sums)

class Maldi_MS():
    """
    Class for storing and processing Maldi-MS data.
    
    Attributes
    ----------
    p : class ImzMLParser
        This is the result of the method ImzMLParser('NN.imzML')
    spectra : list
        A list of sublists containing two ndarrays: m/z and intensities
    new_spectra : list
        A list of sublists containing processed spectra
    is_norm : boolean
        are there normalized spectra?
    is_centroid : boolean
        are there centroid data
    coordinates : list
        A list of tuples containing the coordinates (x, y, z)
    metadata : dict
        A nested dictionary with the metadata of the measurement
    num_spectra : int
        Number of spectra in the list spectra

    Methods
    -------
    __init__(filename: str)
        class constructor
    check_i(i: int)
        check whether i is in the interval [0, num_spectra-1]
    get_num_spectra()
        get the number of spectra
    get_index(y: int, x: int)
        get the index of the spectrum at coordinates (x, y, 1)
    get_coordinates(i: int)
        get the coordinates (x, y, 1) of spectrum[i]
    get_spectrum(i: int)
        get a list with m/z and intensities of spectrum[i]
    get_all_spectra()
        get a list of sublists with all spectra
    plot_spectrum(i: int, fmt : str)
        plot spectrum[i] with matplotlib.pyplot
    get_ion_image(mz: float, tol: float)
        get a 2D ndarray with an ion image at m/z +/- tol
    plot_ion_image(image: ndarray)
        2D plot of an ion image
    get_metadata_json()
        get a string of the metadata in JSON format
    get_metadata()
        get a dictionary with selected metadata
    normalize(norm: str, mz0: float = 121.0444, tol: float = 0.003)
        normalize the spectra by different methods: tic, rms, median, peak
    getionimage_new(p, mz_value, tol=0.1, z=1, reduce_func=sum)
        Get an image representation of the intensity distribution
        of the ion with specified m/z value.
    get_percentile(percentage: float)
        calculate the percentile of the intensities for a given percentage
    noise_reduction(percentage: float = 0.1)
        remove small peaks < limit
    remove_hotspots(percentage: float = 99.0)
        cut all peaks with an intensity greater than the n% percentile
    check_centroid()
        is the spectrum in centroid mode?
    centroid_data()
        calculation of centroid data
    """

    def __init__(self, filename: str):
        """
        class constructor
        
        Parameters
        ----------
        filename : str
            Path and file name of the imzML file
        """

        if not os.path.isfile(filename):        # Check if the file exists
            raise FileNotFoundError(-1, 'The file ' + filename + ' don\'t exist')

        parser = ImzMLParser(filename)
        self.p = parser
        self.new_spectra = []       # processed copy (empty = not processed)
        self._denoised = None       # result of noise reduction (pipeline base)
        self.processing_log = []    # ordered pre-processing steps and parameters
        self._base_log = []         # steps that replaced the acquired data
        self.coordinates = [tuple(c) for c in parser.coordinates]
        self.is_norm = False
        self.is_centroid = False
        self.norm_type = 'original' # Lennart
        self.n_unnormalizable = 0   # spectra left at zero by normalize()
        self._xyz = None

        try:                        # one sequential pass over the .ibd file
            self.spectra = store_from_parser(parser)
        except BulkReadUnsupported as exc:      # unusual layout: slow path
            warnings.warn(f"bulk read not possible ({exc}); reading "
                          "spectrum by spectrum", RuntimeWarning)
            self.spectra = PeakStore.from_spectra(
                [list(parser.getspectrum(i))
                 for i in range(len(self.coordinates))])

        self.metadata = parser.metadata.pretty()        # nested dictionary
        self.declared_type = spectrum_type_from_metadata(self.metadata)
        self.num_spectra = len(self.coordinates)        # number of spectra
        self.mz_range = acquired_range(self.spectra)    # (min, max) m/z

    def check_i(self, i: int):
        """
        check whether index i is in the interval [0, num_spectra-1]

        Parameter
        ---------
        i : int
            Index of a spectrum

        Returns
        -------
        int
            i if 0 <= i < num_spectra
            0 if i < 0
            num_spectra-1 if i >= num_spectra
        """

        try:
            i = int(i)
        except BaseException as err:
            print('Error:', err)
            i = 0

        # Is 0 <= i < self.num_spectra?
        if i < 0:
            i = 0
        elif i >= self.num_spectra:
            i = self.num_spectra - 1
        return i

    def get_num_spectra(self):
        """
        get the number of spectra

        Returns
        -------
        int
            the number of spectra
        """

        return self.num_spectra

    def get_index(self, y: int, x: int):
        """
        get the index of the spectrum at coordinates (x, y, 1)

        Parameters
        ----------
        y : int
        x : int
            coordinates x and y of the spectrum

        Returns
        -------
        int
            index i of spectrum at coordinates (x, y, 1)
            -1 if the coordinates are unknown
        """

        # Find the index (i) of a mass spectrum at the position (x, y, 1).
        # (21.02.2023)
        try:
            return self.coordinates.index((x, y, 1))
        except BaseException:
            return -1

    def get_coordinates(self, i: int):
        """
        get the coordinates (x, y, 1) of spectrum[i]


        Parameter
        ---------
        i : int
            index of spectrum[i]

        Returns
        -------
        tuple
            the coordinates (x, y, 1) of spectrum[i]
        """

        i = self.check_i(i)
        return self.coordinates[i]

    def _active(self):
        """store of the spectra currently in use (processed if any)"""
        return self.new_spectra if len(self.new_spectra) else self.spectra

    def get_spectrum(self, i: int):
        """
        get a list with m/z and intensities for spectrum[i]

        Parameter
        ---------
        i : int
            index of spectrum[i]

        Returns
        -------
        list
            A list of two ndarrays (views): m/z and intensities
        """

        i = self.check_i(i)
        return self._active()[i]

    def get_all_spectra(self):
        """
        get all spectra currently in use (processed if any)

        Returns
        -------
        PeakStore
            list-like; ``store[i]`` is ``[mz, intensities]`` (views)
        """
        return self._active()

    def plot_spectrum(self, i: int = 0, fmt: str = '-'):
        """
        plot spectrum[i] with matplotlib.pyplot

        Parameter
        ---------
        i : int
            index of spectrum[i]
        fmt : str
            line style or marker
        """

        if self.is_norm or self.is_centroid:
            mz, intensities = self.new_spectra[i]
        else:
            mz, intensities = self.spectra[i]

        fig, ax = plt.subplots()

        if self.is_centroid:
            ax.stem(mz, intensities, markerfmt='none')
        else:
            ax.plot(mz, intensities, fmt)

        coord = self.get_coordinates(i)
        title1 = 'Spectrum %s # %d' % (coord, i)
        ax.set(xlabel = 'm/z', ylabel = 'Intensity', title = title1)
        plt.show()

    def _pixel_arrays(self):
        if self._xyz is None:
            c = np.asarray(self.coordinates, dtype=np.int64).reshape(-1, 3)
            self._xyz = (c[:, 0], c[:, 1], c[:, 2])
        return self._xyz

    def get_ion_image(self, mz: float, tol: float = 0.1):
        """
        get a 2D numpy.ndarray with a single ion image at m/z +/- tol

        All peaks with mz - tol <= m/z <= mz + tol are summed, on the
        spectra currently in use (raw, or after pre-processing).

        Parameters
        ----------
        mz : float
            m/z value
        tol : float
            tolerance of the m/z value (Da)

        Returns
        -------
        numpy.ndarray
            2D ndarray (y, x) with an single ion image at given m/z +/- tol
        """
        tol = abs(tol)
        try:
            store = self._active()
            if not store.is_sorted:         # unusual data: slow reference
                return self._ion_image_loop(mz, tol)
            xs, ys, zs = self._pixel_arrays()
            im = np.zeros((self.p.imzmldict["max count of pixels y"],
                           self.p.imzmldict["max count of pixels x"]))
            sums = window_sums(store, [mz - tol], [mz + tol])[0]
            ok = zs == 1
            im[ys[ok] - 1, xs[ok] - 1] = sums[ok]
            return im
        except IndexError as exc:
            raise RuntimeError("Error: metadata is incorrect") from exc

    def _ion_image_loop(self, mz, tol):
        """reference implementation (per-pixel Python loop)"""
        im = np.zeros((self.p.imzmldict["max count of pixels y"],
                       self.p.imzmldict["max count of pixels x"]))
        for i, (x, y, z_) in enumerate(self.coordinates):
            if z_ == 1:
                mzs, ints = map(np.asarray, self._active()[i])
                lo = np.searchsorted(mzs, mz - tol, side="left")
                hi = np.searchsorted(mzs, mz + tol, side="right")
                im[y - 1, x - 1] = ints[lo:hi].sum()
        return im

    def plot_ion_image(self, image, mz: float):
        """
        plot the ion image calculated by the function get_ion_image()

        Parameters
        ----------
        image : ndarray
            2D ion image
        """

        # (27.09.2023)
        fig, ax = plt.subplots()
        img = ax.imshow(image, interpolation='nearest', cmap='inferno')
        title1 = 'm/z = %.4f Da' % (mz)
        ax.set(xlabel = 'x', ylabel = 'y', title = title1)
        plt.colorbar(img)
        #return fig

    def get_metadata_json(self):
        """
        get a string of the metadata in JSON format

        Returns
        -------
        str
            all metadata as a string in JSON format
        """

        return json.dumps(self.metadata, sort_keys=False, indent=4)

    def get_metadata(self):
        """
        get a dictionary with selected metadata

        Returns
        -------
        dict
            dictionary with selected metadata
        """

        # Read the dictionary p.metadata.pretty() to extract some metadata.
        # (23.02.2023)

        meta = self.metadata
        d = dict()

        if 'sf1' in meta['file_description']['source_files'].keys():
            d['name'] = meta['file_description']['source_files']['sf1']['name']
        elif 'SF1' in meta['file_description']['source_files'].keys():
            d['name'] = meta['file_description']['source_files']['SF1']['name']
        
        if 'scan1' in meta['referenceable_param_groups'].keys():
            d['filter string'] = \
                meta['referenceable_param_groups']['scan1']['filter string']
                
        if 'spectrum1' in meta['referenceable_param_groups'].keys() \
            and 'noise level' in meta['referenceable_param_groups']['spectrum1'].keys():
            d['noise level'] = \
                meta['referenceable_param_groups']['spectrum1']['noise level']
        
        if 'samples' in meta.keys():
            sample_keys = list(meta['samples'].keys())
            if len(sample_keys) == 1:
                d['samples'] = sample_keys[0]
            else:
                d['samples'] = sample_keys


        d['max count x'] = self.p.imzmldict["max count of pixels x"]
        d['max count y'] = self.p.imzmldict["max count of pixels y"]
        if 'scansettings1' in meta['scan_settings'].keys():
            d['pixel size x'] = \
                meta['scan_settings']['scansettings1']['pixel size (x)']
            d['pixel size y'] = \
                meta['scan_settings']['scansettings1']['pixel size y']
        elif 'scanSettings0' in meta['scan_settings'].keys():
            d['pixel size x'] = \
                meta['scan_settings']['scanSettings0']['pixel size (x)']
            d['pixel size y'] = \
                meta['scan_settings']['scanSettings0']['pixel size y']
        elif 'scan1' in meta['scan_settings'].keys():
            d['pixel size x'] = \
                meta['scan_settings']['scan1']['pixel size (x)']
            d['pixel size y'] = \
                meta['scan_settings']['scan1']['pixel size (x)']
        elif 'scansetting1' in meta['scan_settings'].keys():
            d['pixel size x'] = \
                meta['scan_settings']['scansetting1']['pixel size (x)']
            d['pixel size y'] = \
                meta['scan_settings']['scansetting1']['pixel size y']

        return d

    _STEP_ORDER = ("noise_reduction", "normalize", "hotspot_removal")

    def _log_step(self, entry):
        """record a pre-processing step; later steps it invalidates go"""
        rank = self._STEP_ORDER.index(entry["step"])
        keep = [e for e in self.processing_log
                if e["step"] not in self._STEP_ORDER
                or self._STEP_ORDER.index(e["step"]) < rank]
        self.processing_log = keep + [entry]

    def reset_preprocessing(self):
        """discard noise reduction / normalization / hotspot removal; the
        spectra currently in use are the (centroided) acquired data again"""
        self.new_spectra = []
        self._denoised = None
        self.is_norm = False
        self.norm_type = 'original'
        self.n_unnormalizable = 0
        self.processing_log = list(self._base_log)

    def normalize(self, norm: str, mz0: float = 121.0444, tol: float = 0.003):
        """
        normalization of the spectra (starts from the noise-reduced data if
        noise_reduction() was run since reset_preprocessing(), else from the
        acquired data; earlier normalization/hotspot removal is discarded)

        Parameters
        ----------
        norm : string
            'original', 'tic' (mean of the non-zero intensities), 'rms',
            'median' (both of the non-zero intensities) or 'peak'
            (100 / maximum within mz0 +/- tol)
        mz0 : float
            m/z value of the reference peak in Da
        tol : float
            tolerance of the m/z value in Da
        """
        base = self._denoised if self._denoised is not None else self.spectra
        self.n_unnormalizable = 0
        self.norm_type = norm
        if norm == 'original':
            self.is_norm = False
            self.new_spectra = self._denoised if self._denoised is not None \
                else []
        else:
            self.new_spectra, self.n_unnormalizable = normalized(
                base, norm, mz0, tol)
            self.is_norm = True
            if norm == 'peak':
                self.norm_type += f" {mz0}"
        entry = {"step": "normalize", "method": norm,
                 "n_unnormalizable": int(self.n_unnormalizable),
                 "zeros": "kept as zero"}
        if norm == 'peak':
            entry.update({"reference_mz": mz0, "tolerance_da": tol})
        self._log_step(entry)
        if self.n_unnormalizable:
            warnings.warn(
                f"{self.n_unnormalizable} of {len(self.spectra)} spectra "
                f"have no usable signal and were set to zero by '{norm}' "
                "normalization",
                RuntimeWarning,
            )



    def getionimage_new(self, p, mz_value, tol=0.1, z=1, reduce_func=sum):
        """kept for compatibility; see get_ion_image"""
        return self.get_ion_image(mz_value, tol)

    def get_percentile(self, percentage: float, store=None):
        """
        calculate the percentile of the intensities for a given percentage

        Parameters
        ----------
        percentage : float or list of floats
            percentage for the percentile to compute
        store : PeakStore, optional
            spectra to use (default: the spectra currently in use)

        Returns
        -------
        percentile : float or list of floats
            calculated percentile of the intensities (zeros excluded unless
            the data are centroided)
        """
        store = self._active() if store is None else store
        all_intensities = store.inten
        if not self.is_centroid:
            all_intensities = all_intensities[all_intensities != 0]
        return np.percentile(all_intensities, percentage)

    def noise_reduction(self, percentage: float = 0.01):
        """
        set peaks below the given percentile of the acquired data to zero

        Starts from the acquired (centroided) spectra every time, so
        repeating it does not accumulate. Run normalize() afterwards.

        Parameters
        ----------
        percentage : float
            percentage for the calculation of the percentile (non-zero
            intensities)
        """
        limit = self.get_percentile(percentage, store=self.spectra)
        print('Noise reduction: limit =', limit)
        inten = self.spectra.inten
        out = np.where((inten != 0) & (inten < limit), 0, inten)
        self._denoised = self.spectra.with_intensities(
            out.astype(inten.dtype, copy=False))
        self.new_spectra = self._denoised
        self.is_norm = False
        self.norm_type = 'original'
        self.n_unnormalizable = 0
        self.processing_log = list(self._base_log)
        self._log_step({"step": "noise_reduction", "percentile": percentage,
                        "limit": float(limit),
                        "rule": "non-zero intensities below the limit set "
                                "to 0"})

    def remove_hotspots(self, percentage: float = 99.0):
        """
        cut all peaks with an intensity greater than the n% percentile
        (applied to the spectra currently in use)
        """
        store = self._active()
        limit = self.get_percentile(percentage, store=store)
        print('Hotspot removal: limit =', limit)
        inten = store.inten
        out = np.where(inten > limit, limit, inten)
        self.new_spectra = store.with_intensities(
            out.astype(inten.dtype, copy=False))
        self._log_step({"step": "hotspot_removal", "percentile": percentage,
                        "limit": float(limit),
                        "rule": "intensities above the limit set to the "
                                "limit"})

    def check_centroid(self):
        """
        Is the spectrum in centroid mode?

        Returns
        -------
        is_centroid : bool
            True: if the spectrum is in centroid mode
            False: else
        """

        # (29.09.2023)
        if self.is_centroid:
            return True
        elif self.declared_type is not None:
            # trust the imzML metadata (MS:1000127 / MS:1000128)
            return self.declared_type == 'centroid'
        else:
            n = self.num_spectra
            i = int(n / 2)
            spectrum = self.spectra[i]
            mz, intensities = spectrum
            min1 = np.min(intensities)
            median1 = np.median(intensities)

            if (min1 > 0.0) or ((min1 == 0) and (median1 == 0)):
                return True
            elif median1 > 0:
                return False

    def centroid_data(self):
        """
        calculation of centroid data; replaces the acquired spectra (and
        discards any pre-processing: run Execute again afterwards)
        """

        # (26.09.2023)
        start_time1 = time.time()       # start time

        centroided = []
        for mz, intensities in self._active():
            mz = np.asarray(mz)
            intensities = np.asarray(intensities)
            mask = intensities != 0     # search for values not equal to zero
            mask = mask.astype(int)     # convert bool to 1 and 0
            diff = np.diff(mask)

            start_indices = np.where(diff == 1)[0]      # find start and end indices
            end_indices   = np.where(diff == -1)[0] + 1

            if mask[0]:                 # Is the first or the last element == 1?
                start_indices = np.insert(start_indices, 0, 0)
            if mask[-1]:
                n = len(mz)
                end_indices = np.append(end_indices, n-1)

            quadrature = integrate.cumulative_trapezoid(intensities, x=mz, \
                initial=0.0)
            # indeterminate integral across the spectrum
            centroided.append(centroid_numba(mz, intensities, quadrature, \
                start_indices, end_indices))

        self.spectra = PeakStore.from_spectra(centroided)
        self._base_log = [{"step": "centroid",
                           "note": "profile data converted to centroids"}]
        self.reset_preprocessing()
        self.is_centroid = True
        self.mz_range = acquired_range(self.spectra)
        stop_time1 = time.time()         # stop time
        print('Calculating centroid data. Run time = %g seconds for %d spectra' \
            % (stop_time1 - start_time1, self.num_spectra))


@jit(nopython=True)
def centroid_numba(mz, intensities, quadrature, start_indices, end_indices):
    """
    Calculate one centroid spectrum

    Parameters
    ----------
    mz : ndarray
        m/z values
    intensities : ndarray
        intensities of the m/z values
    quadreature : ndarray
        indeterminate integral across the spectrum
    start_indices : ndarray
        indices of the last m/z values before the peaks
    end_indices : ndarray
        indices of the first m/z value after the peak

    Returns
    -------
    [new_mz, new_intensities] : list of two ndarrays
        m/z values and intensities of the centroid spectrum
    """
    
    csum_mz_int = np.cumsum(mz * intensities)
    # cumulative sum over (m/z * intensity)
    csum_int = np.cumsum(intensities)
    # cumulative sum over all intensities

    new_mz = np.zeros(len(start_indices))
    new_intensities = np.zeros(len(start_indices))

    for i in range(len(start_indices)):
        start = start_indices[i]
        end = end_indices[i]
        sum_mz_int = csum_mz_int[end] - csum_mz_int[start]
        # sum over m/z * intensity from start to end
        sum_int = csum_int[end] - csum_int[start]
        # sum over the intensities from start to end

        new_mz[i] = sum_mz_int / sum_int
        new_intensities[i] = quadrature[end] - quadrature[start]

    return [new_mz, new_intensities]
