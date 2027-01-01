from fine_tuning.metrics import citations, compute_metrics, contains_answer, is_refusal


def test_is_refusal_ignores_case():
    assert is_refusal("i DON'T know.")
    assert not is_refusal("Chile [1]")


def test_citations_ignore_order():
    assert citations("Chile [3][1]") == citations("Chile [1][3]")


def test_contains_answer_matches_whole_words_only():
    assert contains_answer("It was Chile.", "Chile [1][2]")
    assert not contains_answer("I do not know", "no [1]")


def test_compute_metrics():
    rows = [
        {"expected": "Chile [1][2]", "prediction": "Chile [1][2]"},
        {"expected": "U2 [3]", "prediction": "I don't know."},
        {"expected": "I don't know.", "prediction": "I don't know."},
        {"expected": "I don't know.", "prediction": "Peru [4]"},
    ]

    assert compute_metrics(rows) == {
        "correct_refusal": 50.0,
        "false_refusal": 50.0,
        "accuracy": 50.0,
        "exact_citations": 50.0,
    }
