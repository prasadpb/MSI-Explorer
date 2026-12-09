"""Dataset summary read from the spectra and the imzML metadata (headless).

Only values that are actually recorded are reported; everything else is
shown as NOT_RECORDED instead of being guessed.
"""
import numpy as np

NOT_RECORDED = "not recorded"

# keys in the pretty-printed metadata that are bookkeeping, not CV terms
_BOOKKEEPING = {
    "type", "id", "order", "components", "software_ref", "version",
    "instrument serial number", "source_file_refs", "targets",
}


def _walk(node):
    """Yield (key, value) for every entry in a nested dict/list."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield key, value
            yield from _walk(value)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk(item)


def flags(node):
    """Names of all CV terms set to True anywhere below node (in order)."""
    seen = []
    for key, value in _walk(node):
        if value is True and key not in seen:
            seen.append(key)
    return seen


def _component_terms(instrument_configs, kind):
    """CV terms set on instrument components of one type."""
    terms = []
    for config in (instrument_configs or {}).values():
        for comp in config.get("components", []) or []:
            if comp.get("type") == kind:
                for key, value in comp.items():
                    if value is True and key not in terms:
                        terms.append(key)
    return terms


def _instrument_models(instrument_configs):
    """Terms set directly on an instrumentConfiguration = instrument model."""
    models = []
    for config in (instrument_configs or {}).values():
        for key, value in config.items():
            if value is True and key not in _BOOKKEEPING and key not in models:
                models.append(key)
    return models


def _join(items):
    return ", ".join(items) if items else NOT_RECORDED


def metadata_summary(metadata):
    """Fields that come from the imzML metadata dict (Maldi_MS.metadata)."""
    meta = metadata or {}
    out = {}

    all_flags = flags(meta.get("referenceable_param_groups", {}))
    all_flags += [f for f in flags(meta.get("file_description", {}))
                  if f not in all_flags]
    polarity = [n for n in ("positive scan", "negative scan") if n in all_flags]
    out["ionization polarity"] = (
        polarity[0].replace(" scan", "") if len(polarity) == 1
        else "mixed" if polarity else NOT_RECORDED
    )

    fd = meta.get("file_description", {})
    out["data mode"] = (
        "processed" if fd.get("processed") is True
        else "continuous" if fd.get("continuous") is True
        else NOT_RECORDED
    )

    configs = meta.get("instrument_configurations", {})
    out["instrument"] = _join(_instrument_models(configs))
    out["ion source"] = _join(_component_terms(configs, "source"))
    out["mass analyzer"] = _join(_component_terms(configs, "analyzer"))
    out["detector"] = _join(_component_terms(configs, "detector"))

    softwares = meta.get("softwares", {})
    out["software"] = _join(
        [f"{s.get('id', k)} {s.get('version', '')}".strip()
         for k, s in softwares.items()]
    )

    names = [sf.get("name") for sf in fd.get("source_files", {}).values()
             if sf.get("name")]
    out["source file"] = _join(names)
    return out


def spectra_summary(spectra, imzmldict=None):
    """Fields computed from the spectra themselves."""
    n = len(spectra)
    out = {"pixels": n}
    imz = imzmldict or {}
    if "max count of pixels x" in imz and "max count of pixels y" in imz:
        out["image size (x, y)"] = (
            int(imz["max count of pixels x"]),
            int(imz["max count of pixels y"]),
        )
    if "pixel size x" in imz:
        out["pixel size (x, y) um"] = (
            imz.get("pixel size x"), imz.get("pixel size y")
        )
    if n == 0:
        return out
    lows = [float(np.min(s[0])) for s in spectra if len(s[0])]
    highs = [float(np.max(s[0])) for s in spectra if len(s[0])]
    if lows:
        out["m/z range"] = (round(min(lows), 4), round(max(highs), 4))
    points = np.array([len(s[0]) for s in spectra])
    out["m/z points per spectrum (min/median/max)"] = (
        int(points.min()), int(np.median(points)), int(points.max())
    )
    peaks = np.array([np.count_nonzero(s[1]) for s in spectra])
    out["peaks per spectrum, nonzero (median)"] = int(np.median(peaks))
    return out


def dataset_summary(ms):
    """Ordered summary dict for a Maldi_MS object."""
    out = spectra_summary(ms.spectra, ms.p.imzmldict)
    declared = getattr(ms, "declared_type", None)
    out["spectrum type"] = declared if declared else NOT_RECORDED
    out.update(metadata_summary(ms.metadata))
    return out
