from pathlib import Path

from run_card_blocks import card_code, run


def test_card_code_concatenates_the_python_fences(tmp_path: Path) -> None:
    card = tmp_path / "README.md"
    card.write_text("# Card\n\n```python\na = 1\n```\n\n```bash\npip install x\n```\n\n```python\nprint(a)\n```\n")

    assert card_code(card) == "a = 1\n\n\nprint(a)\n"


def test_run_reports_success_and_the_failure_tail(tmp_path: Path) -> None:
    good, bad = tmp_path / "good.md", tmp_path / "bad.md"
    good.write_text('```python\nprint("ok")\n```\n')
    bad.write_text('```python\nraise SystemExit("boom")\n```\n')

    assert run("good", good, timeout=60) == ("good", None)
    name, error = run("bad", bad, timeout=60)
    assert name == "bad"
    assert error is not None and error.endswith("boom")
