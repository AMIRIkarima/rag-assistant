import json

import pytest
from eval import run_eval

# --- wilson -----------------------------------------------------------------


def test_wilson_is_symmetric_around_one_half():
    lower, upper = run_eval.wilson(5, 10)
    assert lower == pytest.approx(0.2366, abs=1e-3)
    assert upper == pytest.approx(0.7634, abs=1e-3)


def test_wilson_with_no_successes_starts_at_zero():
    lower, upper = run_eval.wilson(0, 10)
    assert lower == pytest.approx(0.0, abs=1e-9)
    assert upper == pytest.approx(0.2775, abs=1e-3)


def test_wilson_with_all_successes_ends_at_one():
    lower, upper = run_eval.wilson(10, 10)
    assert lower == pytest.approx(0.7225, abs=1e-3)
    assert upper == pytest.approx(1.0, abs=1e-9)


def test_wilson_interval_narrows_with_more_data():
    small = run_eval.wilson(5, 10)
    large = run_eval.wilson(50, 100)
    assert (large[1] - large[0]) < (small[1] - small[0])


@pytest.mark.parametrize(
    ("successes", "total", "z"),
    [(1, 0, 1.96), (-1, 10, 1.96), (11, 10, 1.96), (5, 10, 0)],
)
def test_wilson_rejects_invalid_arguments(successes, total, z):
    with pytest.raises(ValueError):
        run_eval.wilson(successes, total, z)


# --- load_questions ---------------------------------------------------------


def write_lines(tmp_path, *lines):
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_load_questions_reads_rows_and_skips_blank_lines(tmp_path):
    first = json.dumps({"question": "What is LIGO?", "source": "0711.3041"})
    second = json.dumps({"question": "What is a chirp?", "source": "0704.0943"})
    path = write_lines(tmp_path, first, "", second, "   ")
    rows = run_eval.load_questions(path)
    assert [row["source"] for row in rows] == ["0711.3041", "0704.0943"]


def test_load_questions_reports_the_line_of_invalid_json(tmp_path):
    good = json.dumps({"question": "q", "source": "s"})
    path = write_lines(tmp_path, good, "{not json")
    with pytest.raises(ValueError, match="line 2"):
        run_eval.load_questions(path)


@pytest.mark.parametrize(
    "row",
    [
        {"question": "q"},  # missing source
        {"source": "s"},  # missing question
        {"question": 1, "source": "s"},  # wrong type
        ["not", "an", "object"],
    ],
)
def test_load_questions_rejects_malformed_rows(tmp_path, row):
    path = write_lines(tmp_path, json.dumps(row))
    with pytest.raises(ValueError, match="Line 1"):
        run_eval.load_questions(path)


def test_load_questions_rejects_empty_values(tmp_path):
    path = write_lines(tmp_path, json.dumps({"question": "  ", "source": "s"}))
    with pytest.raises(ValueError, match="empty"):
        run_eval.load_questions(path)


def test_load_questions_rejects_a_file_without_questions(tmp_path):
    path = write_lines(tmp_path, "", "")
    with pytest.raises(ValueError, match="No evaluation questions"):
        run_eval.load_questions(path)


def test_shipped_questions_file_is_valid():
    rows = run_eval.load_questions()
    assert len(rows) >= 1


# --- evaluate ---------------------------------------------------------------


def fake_retrieve_factory(sources_by_question):
    def fake_retrieve(question, k):
        sources = sources_by_question[question][:k]
        return [("text", {"source": source}) for source in sources]

    return fake_retrieve


def test_evaluate_computes_hit_rate_and_mrr(monkeypatch, capsys):
    monkeypatch.setattr(
        run_eval,
        "retrieve",
        fake_retrieve_factory({"q1": ["other", "target1"], "q2": ["x", "y"]}),
    )
    rows = [
        {"question": "q1", "source": "target1"},  # found at rank 2
        {"question": "q2", "source": "target2"},  # never found
    ]
    run_eval.evaluate(rows, k_values=(1, 3))
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith("k=1: hit@k=0.00")
    assert "MRR=0.00" in lines[0]
    assert lines[1].startswith("k=3: hit@k=0.50")
    assert "MRR=0.25" in lines[1]


def test_evaluate_ignores_a_pdf_suffix_on_the_expected_source(monkeypatch, capsys):
    monkeypatch.setattr(run_eval, "retrieve", fake_retrieve_factory({"q": ["paper"]}))
    run_eval.evaluate([{"question": "q", "source": "paper.pdf"}], k_values=(1,))
    assert "hit@k=1.00" in capsys.readouterr().out


def test_evaluate_rejects_no_rows():
    with pytest.raises(ValueError, match="At least one"):
        run_eval.evaluate([])


def test_evaluate_rejects_non_positive_k():
    with pytest.raises(ValueError, match="greater than zero"):
        run_eval.evaluate([{"question": "q", "source": "s"}], k_values=(0,))
