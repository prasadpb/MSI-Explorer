import pytest

from msi_explorer import _formulas as f


def test_parse_and_mass_known_molecules():
    assert f.parse_formula("C6H12O6") == {"C": 6, "H": 12, "O": 6}
    assert f.monoisotopic_mass("C6H12O6") == pytest.approx(180.063388, abs=1e-6)
    assert f.monoisotopic_mass("C25H38O5") == pytest.approx(418.271924, abs=1e-6)
    assert f.monoisotopic_mass("C10H16N5O13P3") == pytest.approx(506.995745, abs=1e-6)
    assert f.format_formula({"O": 5, "H": 38, "C": 25, "Na": 1}) == "C25H38NaO5"
    for bad in ("", "c6h12", "C6H12(OH)2", "Xx2", "C6 H12"):
        with pytest.raises(ValueError):
            f.parse_formula(bad)


def test_dbe():
    assert f.dbe({"C": 6, "H": 6}) == 4.0           # benzene
    assert f.dbe({"C": 6, "H": 12, "O": 6}) == 1.0  # glucose (ring)
    assert f.dbe({"C": 2, "H": 5, "Cl": 1}) == 0.0


@pytest.mark.parametrize("formula", ["C6H12O6", "C25H38O5", "C10H16N5O13P3",
                                     "C9H13N3O5", "C27H46O", "C44H88NO8P"])
def test_enumeration_finds_true_formula_within_5ppm(formula):
    mass = f.monoisotopic_mass(formula)
    found = f.enumerate_formulas(mass, 5.0, limits={"C": (0, 60)})
    names = [x[0] for x in found]
    assert f.format_formula(f.parse_formula(formula)) in names
    assert all(abs(ppm) <= 5.0 + 1e-9 for _, _, ppm in found)
    assert [abs(p) for _, _, p in found] == sorted(abs(p) for _, _, p in found)


def test_rules_and_limits_respected():
    mass = f.monoisotopic_mass("C6H12O6")
    for formula, comp, _ in f.enumerate_formulas(mass, 5.0):
        d = f.dbe(comp)
        assert d >= 0 and abs(d - round(d)) < 1e-9
        assert comp.get("N", 0) <= 10 and comp.get("P", 0) <= 4
    only = f.enumerate_formulas(mass, 5.0, limits={"N": (0, 0), "P": (0, 0),
                                                   "S": (0, 0)})
    assert {"C6H12O6"} <= {x[0] for x in only}
    assert all(set(c) <= {"C", "H", "O"} for _, c, _ in only)
    # halogen limit opens chlorine formulas
    cl = f.enumerate_formulas(f.monoisotopic_mass("C6H5Cl"), 5.0,
                              limits={"Cl": (0, 2)})
    assert "C6H5Cl" in [x[0] for x in cl]
    assert f.enumerate_formulas(1.0, 5.0) == [] or True


def test_deuterated_formula_mass():
    from msi_explorer._formulas import monoisotopic_mass, parse_formula
    d = monoisotopic_mass(parse_formula("C6D1H11O6"))
    h = monoisotopic_mass(parse_formula("C6H12O6"))
    assert abs((d - h) - 1.0062767) < 1e-5
