"""Molecular formulas: parsing, monoisotopic mass, enumeration (headless)."""
import re

# monoisotopic masses of the most abundant isotope (u)
MASS = {
    "H": 1.00782503207, "D": 2.01410177812, "C": 12.0, "N": 14.0030740048,
    "O": 15.99491461956, "P": 30.97376163, "S": 31.97207100,
    "Na": 22.9897692809, "K": 38.96370668, "Cl": 34.96885268,
    "F": 18.99840322, "Br": 78.9183371, "I": 126.904473,
    "Se": 79.9165213, "Si": 27.9769265325, "B": 11.0093054,
    "Fe": 55.9349375, "Mg": 23.9850417, "Ca": 39.96259098,
    "Zn": 63.9291422, "Cu": 62.9295975, "Li": 7.0160040,
}
VALENCE = {"H": 1, "D": 1, "C": 4, "N": 3, "O": 2, "P": 3, "S": 2, "F": 1,
           "Cl": 1, "Br": 1, "I": 1, "Si": 4}
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula(text):
    """'C6H12O6' -> {'C': 6, 'H': 12, 'O': 6}. No parentheses, no charge."""
    text = text.strip()
    counts = {}
    pos = 0
    for m in _TOKEN.finditer(text):
        if m.start() != pos:
            break
        pos = m.end()
        el = m.group(1)
        if el not in MASS:
            raise ValueError(f"Unsupported element {el!r} in {text!r}")
        counts[el] = counts.get(el, 0) + int(m.group(2) or 1)
    if pos != len(text) or not counts:
        raise ValueError(f"Cannot parse formula {text!r}")
    return counts


def format_formula(counts):
    """Hill order (C, H, then alphabetical)."""
    order = [e for e in ("C", "H") if e in counts] + sorted(
        e for e in counts if e not in ("C", "H"))
    return "".join(f"{e}{counts[e] if counts[e] > 1 else ''}" for e in order
                   if counts[e] > 0)


def monoisotopic_mass(formula):
    """Monoisotopic mass of a formula string or composition dict."""
    counts = parse_formula(formula) if isinstance(formula, str) else formula
    return sum(MASS[e] * n for e, n in counts.items())


def dbe(counts):
    """Double-bond equivalents (rings + pi bonds)."""
    c = counts.get("C", 0) + counts.get("Si", 0)
    h = counts.get("H", 0) + sum(counts.get(x, 0)
                                 for x in ("F", "Cl", "Br", "I"))
    n = counts.get("N", 0) + counts.get("P", 0)
    return c - h / 2.0 + n / 2.0 + 1.0


DEFAULT_LIMITS = {"C": (0, 100), "H": (0, 200), "N": (0, 10), "O": (0, 25),
                  "P": (0, 4), "S": (0, 4)}
RATIO_LIMITS = {"H/C": (0.2, 3.1), "N/C": (0, 1.3), "O/C": (0, 2.0),
                "P/C": (0, 0.5), "S/C": (0, 0.8)}


def enumerate_formulas(neutral_mass, tol_ppm=5.0, limits=None,
                       ratio_rules=True, max_results=200):
    """
    Candidate neutral formulas for a monoisotopic mass.

    Parameters
    ----------
    neutral_mass : float
    tol_ppm : float
    limits : dict element -> (min, max), optional
        default C, H, N, O, P, S; add e.g. {"Na": (0, 1), "Cl": (0, 2)}
    ratio_rules : bool
        apply loose element-ratio limits (H/C 0.2-3.1, N/C <= 1.3, O/C <= 2,
        P/C <= 0.5, S/C <= 0.8) when C > 0
    max_results : int

    Returns
    -------
    list of (formula_text, composition, ppm_error), sorted by |ppm|.
    Rules: non-negative integer double-bond equivalents (closed-shell
    neutral molecule). A formula is a candidate, not an identification.
    """
    lim = dict(DEFAULT_LIMITS)
    lim.update(limits or {})
    others = [e for e in lim if e not in ("C", "H")]
    tol = neutral_mass * tol_ppm * 1e-6
    out = []

    def rec(i, counts, mass):
        if i == len(others):
            rest = neutral_mass - mass
            cmin, cmax = lim.get("C", (0, 0))
            hmin, hmax = lim.get("H", (0, 0))
            for c in range(cmin, cmax + 1):
                r = rest - c * MASS["C"]
                if r < -tol:
                    break
                h = int(round(r / MASS["H"]))
                if h < hmin or h > hmax:
                    continue
                m = mass + c * MASS["C"] + h * MASS["H"]
                if abs(m - neutral_mass) > tol:
                    continue
                comp = dict(counts)
                if c:
                    comp["C"] = c
                if h:
                    comp["H"] = h
                if not comp:
                    continue
                d = dbe(comp)
                if d < 0 or abs(d - round(d)) > 1e-9:
                    continue
                if ratio_rules and c > 0:
                    if not RATIO_LIMITS["H/C"][0] <= h / c <= \
                            RATIO_LIMITS["H/C"][1]:
                        continue
                    if any(comp.get(e, 0) / c > RATIO_LIMITS[f"{e}/C"][1]
                           for e in ("N", "O", "P", "S")):
                        continue
                out.append((format_formula(comp), comp,
                            (m - neutral_mass) / neutral_mass * 1e6))
            return
        el = others[i]
        lo, hi = lim[el]
        for n in range(lo, hi + 1):
            m = mass + n * MASS[el]
            if m > neutral_mass + tol:
                break
            c2 = dict(counts)
            if n:
                c2[el] = n
            rec(i + 1, c2, m)

    rec(0, {}, 0.0)
    out.sort(key=lambda t: abs(t[2]))
    return out[:max_results]
