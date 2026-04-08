from src.data.preprocess import clean_text, preprocess_abstract


def test_clean_text_removes_special_chars_and_numbers() -> None:
    text = "Graph Neural Networks 2.0!!! Improve @ scale in 2024."
    cleaned = clean_text(text)
    assert "2" not in cleaned
    assert "@" not in cleaned
    assert cleaned.startswith("graph neural")


def test_preprocess_abstract_returns_non_empty_tokens() -> None:
    abstract = "This paper introduces a robust optimization method for language model adaptation and representation learning."
    tokens = preprocess_abstract(abstract)
    assert isinstance(tokens, list)
    assert len(tokens) > 3
    assert all(token.isalpha() for token in tokens)
