import msi_explorer._cli as cli


def test_checks_pass_on_bundled_example():
    rows = {n: (ok, d) for n, ok, d in cli.run_checks()}
    assert rows["bundled example"][0], rows["bundled example"]
    assert rows["numpy"][0] and rows["scipy"][0]
    for k in rows:
        if k.startswith("analysis module"):
            assert rows[k][0], (k, rows[k])


def test_missing_example_is_reported_not_raised(tmp_path):
    rows = {n: (ok, d) for n, ok, d in
            cli.run_checks(str(tmp_path / "none.imzML"))}
    assert not rows["bundled example"][0]


def test_print_checks_return_value():
    lines = []
    assert cli.print_checks([("a", True, "x")], out=lines.append)
    assert not cli.print_checks([("a", False, "x")], out=lines.append)
    assert any("TROUBLESHOOTING" in l for l in lines)


def test_main_check_and_version(capsys):
    assert cli.main(["--version"]) == 0
    assert cli.main(["--check"]) == 0
    assert "bundled example" in capsys.readouterr().out
