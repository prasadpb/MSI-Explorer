"""Adduct arithmetic: regression against the arithmetic the GUI used before."""
import pytest

from msi_explorer import _adducts as ad


def old_recalculate(M, adduct):
    """Verbatim copy of the former SelectionWindow.recalculate_masses."""
    charge = 0
    value = 0
    if adduct == "M + IsoProp + Na + H":
        charge -= 1
    adduct = adduct.split()
    f = lambda a, b: a + b
    mass = None
    while len(adduct) > 0:
        times = 1
        if adduct[0] == "+":
            f = lambda a, b: a + b
        elif adduct[0] == "-":
            f = lambda a, b: a - b
        elif adduct[0][0].isdigit():
            times = int(adduct[0][0])
            adduct[0] = adduct[0][1:]
        if adduct[0] == "M":
            mass = times
        elif adduct[0] == "H":
            charge = f(charge, times); value = f(value, times * 1.007276)
        elif adduct[0] == "Na":
            charge = f(charge, times); value = f(value, times * 22.989218)
        elif adduct[0] == "NH4":
            charge = f(charge, times); value = f(value, times * 18.033823)
        elif adduct[0] == "K":
            charge = f(charge, times); value = f(value, times * 38.963158)
        elif adduct[0] == "ACN":
            value = f(value, times * 41.026547)
        elif adduct[0] == "CH3OH":
            value = f(value, times * 32.026213)
        elif adduct[0] == "IsoProp":
            value = f(value, times * 60.058064)
        elif adduct[0] == "DMSO":
            value = f(value, times * 78.013944)
        elif adduct[0] == "H2O":
            value = f(value, times * 18.011114)
        elif adduct[0] == "FA":
            value = f(value, times * 46.005477)
        elif adduct[0] == "Hac":
            value = f(value, times * 60.021127)
        elif adduct[0] == "TFA":
            value = f(value, times * 113.992862)
        elif adduct[0] == "Cl":
            charge = f(charge, -times); value = f(value, times * 34.969402)
        elif adduct[0] == "Br":
            charge = f(charge, -times); value = f(value, times * 78.918885)
        adduct = adduct[1:]
    return (M * mass + value) / abs(charge)


@pytest.mark.parametrize("adduct", ad.POSITIVE + ad.NEGATIVE)
def test_matches_previous_arithmetic(adduct):
    for M in (90.0317, 300.1234, 785.5):
        assert ad.mz_from_neutral(M, adduct) == pytest.approx(
            old_recalculate(M, adduct), abs=1e-9)


@pytest.mark.parametrize("adduct", ad.POSITIVE + ad.NEGATIVE)
def test_round_trip_and_polarity(adduct):
    M = 418.271924
    assert ad.neutral_from_mz(ad.mz_from_neutral(M, adduct), adduct) == \
        pytest.approx(M, abs=1e-9)
    expected = "positive" if adduct in ad.POSITIVE else "negative"
    assert ad.polarity_of(adduct) == expected


def test_known_values_and_errors():
    assert ad.mz_from_neutral(180.063388, "M + H") == pytest.approx(181.070664, abs=1e-5)
    assert ad.mz_from_neutral(180.063388, "M - H") == pytest.approx(179.056112, abs=1e-5)
    with pytest.raises(ValueError):
        ad.parse_adduct("M + ACN")          # uncharged
    with pytest.raises(ValueError):
        ad.parse_adduct("M + Xx")
    with pytest.raises(ValueError):
        ad.parse_adduct("H")


def test_compositions():
    comp, z = ad.ion_composition({"C": 6, "H": 12, "O": 6}, "M + Na")
    assert comp == {"C": 6, "H": 12, "O": 6, "Na": 1} and z == 1
    comp, z = ad.ion_composition({"C": 6, "H": 12, "O": 6}, "M - H2O - H")
    assert comp == {"C": 6, "H": 9, "O": 5} and z == -1
    comp, _ = ad.ion_composition({"C": 6, "H": 12, "O": 6}, "2M + H")
    assert comp == {"C": 12, "H": 25, "O": 12}
    with pytest.raises(ValueError):
        ad.ion_composition({"C": 1, "H": 1}, "M - H2O - H")
    assert ad.neutral_composition({"C": 16, "H": 31, "O": 2}, "M - H") == \
        {"C": 16, "H": 32, "O": 2}
    assert ad.neutral_composition({"C": 12, "H": 25, "O": 12}, "2M + H") is None


def test_selection_window_delegates_unchanged():
    from msi_explorer._selection import SelectionWindow

    class Stub:
        metabolites = {"180.0634": [("Glucose", "C6H12O6")],
                       "90.0317": [("DHA", "C3H6O3")]}

    stub = Stub()
    SelectionWindow.recalculate_masses(stub, "M + Na")
    assert set(stub.modified_metabolites) == {
        str(round(old_recalculate(180.0634, "M + Na"), 4)),
        str(round(old_recalculate(90.0317, "M + Na"), 4))}
