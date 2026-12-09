"""Headless tests for reading database CSV files."""
import csv
import os

from msi_explorer._dbio import read_database

DB_DIR = "src/msi_explorer/databases"


def _write(tmp_path, text, name="db.csv", encoding="utf-8"):
    path = tmp_path / name
    path.write_text(text, encoding=encoding)
    return str(path)


def test_template_header_is_skipped_silently(tmp_path):
    path = _write(tmp_path, "M/Z value,Name,Description\n180.0634,Glucose,C6H12O6\n")
    entries, skipped = read_database(path)
    assert entries == [("180.0634", "Glucose", "C6H12O6")]
    assert skipped == []


def test_blank_lines_missing_and_extra_columns(tmp_path):
    path = _write(tmp_path, "\n100.5\n\n200.25,Name only\n300,A,B,extra,more\n,,\n")
    entries, skipped = read_database(path)
    assert entries == [
        ("100.5", "", ""),
        ("200.25", "Name only", ""),
        ("300", "A", "B"),
    ]
    assert skipped == []


def test_bom_and_comma_decimal_mark(tmp_path):
    path = _write(tmp_path, '"180,0634",Glucose,C6H12O6\n', encoding="utf-8-sig")
    entries, _ = read_database(path)
    assert entries == [("180.0634", "Glucose", "C6H12O6")]


def test_semicolon_delimiter(tmp_path):
    path = _write(tmp_path, "180,0634;Glucose;C6H12O6\n244,0882;Biotin;C10H16N2O3S\n")
    entries, _ = read_database(path)
    assert [e[0] for e in entries] == ["180.0634", "244.0882"]
    assert entries[1][1] == "Biotin"


def test_bad_rows_after_the_first_line_are_reported(tmp_path):
    path = _write(tmp_path, "mz,name\n100.0,A\nabc,B\n\n200.0,C\n")
    entries, skipped = read_database(path)
    assert [e[0] for e in entries] == ["100.0", "200.0"]
    assert skipped == [(3, ["abc", "B"])]


def test_bundled_databases_match_plain_csv_read():
    for file in os.listdir(DB_DIR):
        if not file.endswith(".csv"):
            continue
        path = os.path.join(DB_DIR, file)
        with open(path, newline="") as f:
            plain = [r for r in csv.reader(f) if r]
        entries, skipped = read_database(path)
        assert skipped == []
        assert len(entries) == len(plain), file
        assert entries[0][0] == plain[0][0].strip()
