"""Reading user and built-in database CSV files (headless).

Columns: m/z, name, description or formula. A header row is optional.
"""
import csv
import os


def _to_number_text(text):
    """Return text normalised to a '.' decimal mark if it is a number, else None."""
    cleaned = text.strip().replace(",", ".")
    try:
        float(cleaned)
    except ValueError:
        return None
    return cleaned


def _xlsx_rows(path):
    """Rows of the first sheet of an .xlsx file as lists of text (openpyxl)."""
    try:
        import openpyxl
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "Reading .xlsx databases needs openpyxl (pip install openpyxl); "
            "alternatively save the sheet as CSV.") from exc
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        for row in workbook.worksheets[0].iter_rows(values_only=True):
            yield ["" if v is None else str(v) for v in row]
    finally:
        workbook.close()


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
    ext = os.path.splitext(str(path))[1].lower()
    if ext == ".xls":
        raise ValueError(
            "Legacy .xls is not supported: open it in Excel and save as .xlsx "
            "or CSV.")
    if ext == ".xlsx":
        rows = _xlsx_rows(path)
        handle = None
    else:
        handle = open(path, newline="", encoding="utf-8-sig")
        sample = handle.read(4096)
        handle.seek(0)
        delimiter = ";" if sample.count(";") > sample.count(",") else ","
        rows = csv.reader(handle, delimiter=delimiter, quotechar='"')
    try:
        first_content_line = True
        for line_number, row in enumerate(rows, start=1):
            # tabs / stray blanks inside cells (seen in curated sheets)
            row = [" ".join(field.split()) for field in row]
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
    finally:
        if handle is not None:
            handle.close()
    return entries, skipped
