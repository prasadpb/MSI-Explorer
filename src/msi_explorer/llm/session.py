"""Analysis session: the dataset, stored results and permissions."""
import numpy as np

from .._plot_utils import acquired_range


class StoredResult:
    def __init__(self, rid, kind, obj, params, summary):
        self.id = rid
        self.kind = kind
        self.obj = obj            # full object; never sent to the model
        self.params = params
        self.summary = summary


class AnalysisSession:
    """Wraps a loaded ``Maldi_MS`` (read-only use) and the results made so far.

    Parameters
    ----------
    ms : Maldi_MS
    fetch : callable(url, data=None) -> Response, optional
        network fetcher for ``annotate_mz`` (default: real fetcher + cache)
    allow_online : bool
        the user's consent for database queries (masses/formulas only)
    allow_excerpts : bool
        the user's consent for small ion-image crops
    approve : callable(str) -> bool
        asked before an excerpt is sent; default refuses
    """

    def __init__(self, ms, fetch=None, allow_online=False,
                 allow_excerpts=False, approve=None):
        self.ms = ms
        self.fetch = fetch
        self.allow_online = bool(allow_online)
        self.allow_excerpts = bool(allow_excerpts)
        self.approve = approve or (lambda preview: False)
        self.results = {}
        self._counts = {}
        self._mean = None

    # -- dataset ---------------------------------------------------------
    @property
    def spectra(self):
        return self.ms.get_all_spectra()

    @property
    def coordinates(self):
        return self.ms.coordinates

    @property
    def shape(self):
        imz = self.ms.p.imzmldict
        return (int(imz["max count of pixels y"]),
                int(imz["max count of pixels x"]))

    @property
    def mz_range(self):
        return acquired_range(self.spectra)

    def mean_spectrum(self):
        """(mz, mean) of all pixels for the isotope check (cached)."""
        from .._mean_spectrum import mean_spectrum

        key = id(self.spectra)
        if self._mean is None or self._mean[0] != key:
            mz, mean, _ = mean_spectrum(self.spectra)
            self._mean = (key, (mz, mean))
        return self._mean[1]

    # -- results ---------------------------------------------------------
    def add_result(self, kind, obj, params, summary):
        n = self._counts.get(kind, 0) + 1
        self._counts[kind] = n
        rid = f"{kind}:{n}"
        self.results[rid] = StoredResult(rid, kind, obj, params, summary)
        return rid

    def get(self, rid, kind=None):
        r = self.results.get(rid)
        if r is None:
            raise KeyError(f"unknown result id {rid!r}; known: "
                           f"{sorted(self.results)}")
        if kind is not None and r.kind != kind:
            raise KeyError(f"{rid!r} is a {r.kind} result, not {kind}")
        return r

    def pixel_mask(self, labels=None):
        from .._patterns import tissue_mask

        return tissue_mask(self.coordinates, self.shape, labels)

    def images_total(self, images):
        return np.asarray(images).reshape(len(images), -1).sum(axis=1)
