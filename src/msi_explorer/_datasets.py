"""Registry of the datasets loaded in one session (headless, no Qt/napari).

Every dataset has a short tag (acronym of the file name, e.g.
``mouse_brain_sagittal_01`` -> ``MBS01``) used in layer names; the full name
is kept in the registry and in layer metadata. One dataset is *active*: the
spectrum window, the analysis windows and the chat agent act on it.
"""
import os
import re
import time
from dataclasses import dataclass, field

MAX_TAG = 6
TAG_RE = re.compile(r"^[A-Za-z0-9_\-]{1,%d}$" % MAX_TAG)
_TOKEN = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
SEP = " @"          # layer name = "<what> @<tag>"


def acronym(name, max_len=MAX_TAG):
    """Short tag from a file name.

    Names that are short already are kept (upper case); longer names become
    the initials of their words, numbers are kept, e.g.
    ``mouse_brain_sagittal_01`` -> ``MBS01``, ``LiverControlRun7`` ->
    ``LCR7``.
    """
    base = re.split(r"[\\/]", str(name))[-1]       # Windows or POSIX path
    stem = os.path.splitext(base)[0]
    tokens = _TOKEN.findall(stem)
    compact = "".join(tokens)
    if not compact:
        return "D"
    if len(compact) <= max_len:
        return compact.upper()
    letters = [t[0].upper() for t in tokens if not t.isdigit()]
    digits = [t for t in tokens if t.isdigit()]
    suffix = digits[-1][-2:] if digits else ""
    head = "".join(letters)[:max(max_len - len(suffix), 1)]
    return (head + suffix) or "D"


def unique_tag(base, taken):
    """``base`` if free; otherwise count up: ``D1`` -> ``D2``, ``MBS01`` ->
    ``MBS02``, ``KIDNEY`` -> ``KIDNE2`` (tags stay within MAX_TAG)."""
    taken = set(taken)
    if base not in taken:
        return base
    m = re.match(r"^(.*?)(\d+)$", base)
    stem, num, width = (m.group(1), int(m.group(2)), len(m.group(2))) if m \
        else (base, 1, 0)
    while True:
        num += 1
        digits = str(num).zfill(width)
        cand = stem[:max(MAX_TAG - len(digits), 1)] + digits
        if cand not in taken:
            return cand


def layer_name(base, tag):
    """``"m/z 119.956 - 120.156"`` -> ``"m/z 119.956 - 120.156 @D1"``"""
    return f"{base}{SEP}{tag}" if tag else base


def retag(name, old, new):
    """Replace the tag suffix of a layer name (also before napari's own
    duplicate counter, e.g. ``"... @D1 [1]"``)."""
    return re.sub(re.escape(SEP + old) + r"(?=$| \[)", SEP + new, name)


def layer_dataset(layer_or_metadata):
    """Tag stored in a layer's (or a metadata dict's) ``dataset`` entry."""
    md = getattr(layer_or_metadata, "metadata", layer_or_metadata)
    return md.get("dataset") if isinstance(md, dict) else None


@dataclass
class Dataset:
    tag: str
    name: str                      # file stem, full
    path: str
    ms: object
    loaded: float = field(default_factory=time.time)
    scale_factor: object = None    # display upscaling used for its layers
    mean_spectra: dict = field(default_factory=dict)

    @property
    def n_spectra(self):
        return len(self.ms.spectra)

    @property
    def nbytes(self):
        try:
            return int(self.ms.spectra.nbytes)
        except AttributeError:
            return 0

    @property
    def shape(self):
        imz = self.ms.p.imzmldict
        return (int(imz["max count of pixels y"]),
                int(imz["max count of pixels x"]))

    def processing(self):
        steps = [e["step"] + (f" ({e['method']})" if "method" in e else "")
                 for e in getattr(self.ms, "processing_log", [])]
        return " -> ".join(steps) if steps else "none"


class DatasetRegistry:
    """Ordered datasets of the session and the active one."""

    def __init__(self):
        self.datasets = {}
        self.active_tag = None

    # -- access ---------------------------------------------------------
    def __len__(self):
        return len(self.datasets)

    def __contains__(self, tag):
        return tag in self.datasets

    def __iter__(self):
        return iter(self.datasets.values())

    @property
    def tags(self):
        return list(self.datasets)

    @property
    def active(self):
        return self.datasets.get(self.active_tag)

    def get(self, tag):
        return self.datasets.get(tag)

    def find_path(self, path):
        norm = os.path.normcase(os.path.abspath(path))
        for d in self:
            if os.path.normcase(os.path.abspath(d.path)) == norm:
                return d
        return None

    @property
    def total_bytes(self):
        return sum(d.nbytes for d in self)

    # -- changes --------------------------------------------------------
    def add(self, ms, path, activate=True):
        name = os.path.splitext(os.path.basename(path))[0]
        tag = unique_tag(acronym(name), self.datasets)
        ds = Dataset(tag=tag, name=name, path=path, ms=ms)
        self.datasets[tag] = ds
        if activate or self.active_tag is None:
            self.active_tag = tag
        return ds

    def set_active(self, tag):
        if tag not in self.datasets:
            raise KeyError(tag)
        self.active_tag = tag
        return self.datasets[tag]

    def rename(self, old, new):
        """Change a tag. Raises ValueError for an invalid or used tag."""
        new = new.strip()
        if old not in self.datasets:
            raise KeyError(old)
        if not TAG_RE.match(new):
            raise ValueError(f"A tag has 1-{MAX_TAG} letters, digits, '_' "
                             "or '-'.")
        if new != old and new in self.datasets:
            raise ValueError(f"The tag {new!r} is already used.")
        ds = self.datasets.pop(old)
        ds.tag = new
        # keep the order of loading
        items = list(self.datasets.items())
        self.datasets = {}
        placed = False
        for k, v in items:
            if not placed and v.loaded > ds.loaded:
                self.datasets[new] = ds
                placed = True
            self.datasets[k] = v
        if not placed:
            self.datasets[new] = ds
        if self.active_tag == old:
            self.active_tag = new
        return ds

    def remove(self, tag):
        """Remove a dataset; the most recently loaded other one becomes
        active. Returns the removed dataset."""
        ds = self.datasets.pop(tag)
        if self.active_tag == tag:
            self.active_tag = (max(self.datasets.values(),
                                   key=lambda d: d.loaded).tag
                               if self.datasets else None)
        return ds
