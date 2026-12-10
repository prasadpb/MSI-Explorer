"""Simulated imzML dataset with known structure for the agent tests."""
import numpy as np
import pytest
from pyimzml.ImzMLWriter import ImzMLWriter

from msi_explorer._maldi_ms_data import Maldi_MS
from msi_explorer.llm.session import AnalysisSession

AXIS = np.linspace(250, 550, 3000)
MZ_CORE = float(AXIS[500])     # strong in the left half (segment A)
MZ_RIM = float(AXIS[1500])     # strong in the right half (segment B)
MZ_ALL = float(AXIS[2500])     # everywhere


def write_dataset(path, nx=14, ny=10, seed=5):
    rng = np.random.default_rng(seed)
    axis = AXIS
    with ImzMLWriter(str(path), mz_dtype=np.float64,
                     intensity_dtype=np.float32, mode="continuous",
                     spec_type="centroid") as w:
        for y in range(ny):
            for x in range(nx):
                inten = rng.gamma(1.0, 1.0, axis.size) * (
                    rng.random(axis.size) < 0.05)
                for mz, amp in ((MZ_CORE, 200.0 * (x < nx // 2)),
                                (MZ_RIM, 200.0 * (x >= nx // 2)),
                                (MZ_ALL, 100.0)):
                    k = int(np.argmin(np.abs(axis - mz)))
                    inten[k] += amp * (0.8 + 0.4 * rng.random())
                w.addSpectrum(axis, inten, (x + 1, y + 1, 1))
    return str(path)


@pytest.fixture(scope="module")
def ms(tmp_path_factory):
    f = write_dataset(tmp_path_factory.mktemp("llm") / "sim.imzML")
    return Maldi_MS(f)


@pytest.fixture
def session(ms):
    return AnalysisSession(ms)
