"""Reading user and built-in database CSV files (headless).

Columns: m/z, name, description or formula. A header row is optional.
"""
import csv


def _to_number_text(text):
    """Return text normalised to a '.' decimal mark if it is a number, else None."""
    cleaned = text.strip().replace(",", ".")
    try:
        float(cleaned)
    except ValueError:
        return None
    return cleaned


def read_database(path):
    """
    Read one database CSV.

    Parameters
    ----------
    path : str

    Returns
    -------
    entries : list of (mz_text, name, description)
        mz_text uses '.' as decimal mark and is exactly what the rest of the
        plug-in uses as the key of an ion
    skipped : list of (line_number, row)
        rows that were ignored although they contain text (first column not a
        number); a header on the first line is not counted, nor are empty rows
    """
    entries = []
    skipped = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        delimiter = ";" if sample.count(";") > sample.count(",") else ","
        reader = csv.reader(handle, delimiter=delimiter, quotechar='"')
        first_content_line = True
        for line_number, row in enumerate(reader, start=1):
            row = [field.strip() for field in row]
            if not any(row):
                continue
            mz = _to_number_text(row[0])
            if mz is None:
                if not first_content_line:
                    skipped.append((line_number, row))
                first_content_line = False
                continue
            first_content_line = False
            name = row[1] if len(row) > 1 else ""
            description = row[2] if len(row) > 2 else ""
            entries.append((mz, name, description))
    return entries, skipped
