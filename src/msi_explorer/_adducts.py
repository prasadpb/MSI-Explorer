"""Adduct arithmetic (headless). Neutral monoisotopic mass <-> ion m/z.

The constants and the parsing rules are those that the SelectionWindow has
always used (kept bit-for-bit so existing databases give the same m/z);
they now live here so they can be tested and used without a GUI.

An adduct string reads like "M + H", "M - H2O - H", "2M + Na", "M + Cl".
Charge and mass shift are accumulated token by token.
"""

POSITIVE = [
    "M + 3H", "M + 2H + Na", "M + H + 2Na", "M + 3Na", "M + 2H",
    "M + H + NH4", "M + H + Na", "M + H + K", "M + ACN + 2H", "M + 2Na",
    "M + 2ACN + 2H", "M + 3ACN + 2H", "M + H", "M + NH4", "M + Na",
    "M + CH3OH + H", "M + K", "M + ACN + H", "M + 2Na - H",
    "M + IsoProp + H", "M + ACN + Na", "M + 2K - H", "M + DMSO + H",
    "M + 2ACN + H", "M + IsoProp + Na + H", "2M + H", "2M + NH4", "2M + Na",
    "2M + K", "2M + ACN + H", "2M + ACN + Na",
]
NEGATIVE = [
    "M - 3H", "M - 2H", "M - H2O - H", "M - H", "M + Na - 2H", "M + Cl",
    "M + K - 2H", "M + FA - H", "M + Hac - H", "M + Br", "M + TFA - H",
    "2M - H", "2M + FA - H", "2M + Hac - H", "3M - H",
]

# token -> (charge per unit, mass per unit)
TOKENS = {
    "H": (1, 1.007276),
    "Na": (1, 22.989218),
    "NH4": (1, 18.033823),
    "K": (1, 38.963158),
    "ACN": (0, 41.026547),
    "CH3OH": (0, 32.026213),
    "IsoProp": (0, 60.058064),
    "DMSO": (0, 78.013944),
    "H2O": (0, 18.011114),
    "FA": (0, 46.005477),
    "Hac": (0, 60.021127),
    "TFA": (0, 113.992862),
    "Cl": (-1, 34.969402),
    "Br": (-1, 78.918885),
}

# elemental composition of each token, for isotope patterns
COMPOSITION = {
    "H": {"H": 1}, "Na": {"Na": 1}, "NH4": {"N": 1, "H": 4}, "K": {"K": 1},
    "ACN": {"C": 2, "H": 3, "N": 1}, "CH3OH": {"C": 1, "H": 4, "O": 1},
    "IsoProp": {"C": 3, "H": 8, "O": 1},
    "DMSO": {"C": 2, "H": 6, "O": 1, "S": 1}, "H2O": {"H": 2, "O": 1},
    "FA": {"C": 1, "H": 2, "O": 2}, "Hac": {"C": 2, "H": 4, "O": 2},
    "TFA": {"C": 2, "H": 1, "F": 3, "O": 2}, "Cl": {"Cl": 1}, "Br": {"Br": 1},
}


def parse_adduct(adduct):
    """
    Parse an adduct string.

    Returns
    -------
    n_m : int
        number of neutral molecules in the ion (2 for "2M + H")
    terms : list of (token, signed_count)
    charge : int
        net charge (signed)
    shift : float
        summed mass shift (Da) of all non-M terms, electrons not added
        separately (proton / ion masses are used)
    """
    tokens = adduct.split()
    charge = -1 if adduct == "M + IsoProp + Na + H" else 0
    shift = 0.0
    n_m = None
    terms = []
    sign = 1
    for tok in tokens:
        if tok == "+":
            sign = 1
            continue
        if tok == "-":
            sign = -1
            continue
        times = 1
        if tok[0].isdigit():
            times, tok = int(tok[0]), tok[1:]
        if tok == "M":
            n_m = times
            continue
        if tok not in TOKENS:
            raise ValueError(f"Unknown adduct component {tok!r} in {adduct!r}")
        z, mass = TOKENS[tok]
        charge += sign * times * z
        shift += sign * times * mass
        terms.append((tok, sign * times))
    if n_m is None:
        raise ValueError(f"Adduct {adduct!r} has no M")
    if charge == 0:
        raise ValueError(f"Adduct {adduct!r} carries no charge")
    return n_m, terms, charge, shift


def mz_from_neutral(neutral_mass, adduct):
    """Ion m/z of a neutral monoisotopic mass for the given adduct."""
    n_m, _, charge, shift = parse_adduct(adduct)
    return (neutral_mass * n_m + shift) / abs(charge)


def neutral_from_mz(mz, adduct):
    """Neutral monoisotopic mass M that gives ``mz`` for the adduct."""
    n_m, _, charge, shift = parse_adduct(adduct)
    return (mz * abs(charge) - shift) / n_m


def polarity_of(adduct):
    """'positive' or 'negative' from the sign of the net charge."""
    return "positive" if parse_adduct(adduct)[2] > 0 else "negative"


def ion_composition(formula_counts, adduct):
    """
    Elemental composition of the ion (neutral formula x n_M plus adduct
    atoms; losses subtract). Returns (dict, charge).
    """
    n_m, terms, charge, _ = parse_adduct(adduct)
    comp = {el: n * n_m for el, n in formula_counts.items()}
    for tok, count in terms:
        for el, n in COMPOSITION[tok].items():
            comp[el] = comp.get(el, 0) + n * count
    if any(v < 0 for v in comp.values()):
        raise ValueError("Adduct removes atoms the formula does not have")
    return {el: v for el, v in comp.items() if v > 0}, charge


def neutral_composition(ion_counts, adduct):
    """
    Neutral formula composition from an *ion* formula (inverse of
    ``ion_composition``) for single-M adducts; None if it is not possible
    (2M adducts, or the ion lacks atoms the adduct would have to contain).
    """
    n_m, terms, _, _ = parse_adduct(adduct)
    if n_m != 1:
        return None
    comp = dict(ion_counts)
    for tok, count in terms:
        for el, n in COMPOSITION[tok].items():
            comp[el] = comp.get(el, 0) - n * count
    if any(v < 0 for v in comp.values()):
        return None
    return {el: v for el, v in comp.items() if v > 0}
