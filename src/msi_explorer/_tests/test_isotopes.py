import numpy as np
import pytest

from msi_explorer import _adducts as ad
from msi_explorer import _formulas as fm
from msi_explorer import _isotopes as iso


def test_pattern_glucose_and_halogens():
    rel, off = iso.isotope_pattern({"C": 6, "H": 12, "O": 6})
    assert rel[0] == 1.0
    assert rel[1] == pytest.approx(0.0686, abs=0.0015)   # 13C, 17O, 2H
    assert rel[2] == pytest.approx(0.0143, abs=0.0010)   # 18O, 13C2
    assert off[1] == pytest.approx(1.0034, abs=0.001)
    rel, _ = iso.isotope_pattern({"C": 6, "H": 5, "Cl": 1})
    assert rel[2] == pytest.approx(0.32, abs=0.02)        # 37Cl
    rel, _ = iso.isotope_pattern({"C": 6, "H": 5, "Br": 1})
    assert rel[2] == pytest.approx(0.973, abs=0.02)       # 81Br / 79Br
    rel, _ = iso.isotope_pattern({"C": 10, "H": 16, "S": 2})
    assert rel[2] > 0.08                                  # 34S


def make_spectrum(comp, charge, scale=1000.0, noise=2.0, seed=0, factor=1.0,
                  drop=()):
    """Centroided spectrum with the ion's isotope peaks on a noise floor."""
    rng = np.random.RandomState(seed)
    rel, off = iso.isotope_pattern(comp)
    mono = fm.monoisotopic_mass(comp)
    z = abs(charge)
    centre = (mono - 0.000549 * np.sign(charge) * z) / z
    mz = np.sort(rng.uniform(centre - 4, centre + 8, 400))
    inten = rng.uniform(0.5, 1.5, mz.size) * noise
    mz = np.concatenate([mz, [centre + off[k] / z for k in range(3)]])
    vals = [scale * rel[k] * (factor if k else 1.0) * (0 if k in drop else 1)
            for k in range(3)]
    inten = np.concatenate([inten, vals])
    order = np.argsort(mz)
    return mz[order], inten[order]


def test_check_consistent_inconsistent_not_assessable():
    comp, z = ad.ion_composition({"C": 25, "H": 38, "O": 5}, "M + H")
    mz, inten = make_spectrum(comp, z)
    assert iso.isotope_check(comp, z, mz, inten, 5.0)["status"] == "consistent"
    # chemical formula with the wrong carbon count: M+1 far too high
    wrong, zz = ad.ion_composition({"C": 25, "H": 38, "O": 5}, "M + H")
    mz2, inten2 = make_spectrum(comp, z, factor=2.5)
    res = iso.isotope_check(wrong, zz, mz2, inten2, 5.0)
    assert res["status"] == "inconsistent" and res["reason"]
    # weak ion: isotope peaks sink into the noise
    mz3, inten3 = make_spectrum(comp, z, scale=15.0, noise=4.0)
    assert iso.isotope_check(comp, z, mz3, inten3, 5.0)["status"] == \
        "not assessable"
    # monoisotopic peak missing
    mz4, inten4 = make_spectrum(comp, z)
    assert iso.isotope_check({"C": 10, "H": 10}, 1, mz4, inten4, 5.0)["status"] \
        == "not assessable"


def test_chlorine_pattern_discriminates():
    with_cl, z = ad.ion_composition({"C": 6, "H": 5, "Cl": 1}, "M + H")
    no_cl, _ = ad.ion_composition({"C": 7, "H": 9}, "M + H")
    mz, inten = make_spectrum(with_cl, z)
    assert iso.isotope_check(with_cl, z, mz, inten, 5.0)["status"] == "consistent"
    # a carbon-only formula of nearly the same nominal mass is contradicted
    mz2, inten2 = make_spectrum(no_cl, z)
    res = iso.isotope_check(with_cl, z, mz2, inten2, 5.0)
    assert res["status"] in ("inconsistent", "not assessable")


def test_negative_ion_and_unknown_element():
    comp, z = ad.ion_composition({"C": 6, "H": 12, "O": 6}, "M - H")
    mz, inten = make_spectrum(comp, z)
    assert iso.isotope_check(comp, abs(z), mz, inten, 5.0)["status"] in (
        "consistent", "not assessable")
    with pytest.raises(ValueError):
        iso.isotope_pattern({"Fe": 1})
