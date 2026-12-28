
from src.retrieval.context_compressor import split_sentences


def test_rs_abbreviation_does_not_split_sentence():
    text = (
        "Meal expenses during official business trips "
        "are reimbursable up to Rs. 1000 per day."
    )

    sentences = split_sentences(text)

    assert len(sentences) == 1
    assert "Rs. 1000 per day" in sentences[0]


def test_multiple_sentences_are_split_correctly():
    text = (
        "Expenses are reimbursable up to Rs. 1000 per day. "
        "All claims must include valid receipts."
    )

    sentences = split_sentences(text)

    assert len(sentences) == 2
    assert "Rs. 1000 per day" in sentences[0]
    assert "valid receipts" in sentences[1]


def test_empty_text_returns_empty_list():
    assert split_sentences("") == []


def test_normal_sentence_splitting():
    text = "Employees can claim expenses. Receipts are mandatory."

    sentences = split_sentences(text)

    assert len(sentences) == 2
