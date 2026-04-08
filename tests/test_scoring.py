from src.scoring.novelty_score import normalize_percentile


def test_normalize_percentile_bounds() -> None:
    assert normalize_percentile(-1.0, 0.0, 10.0) == 0.0
    assert normalize_percentile(11.0, 0.0, 10.0) == 1.0
    mid = normalize_percentile(5.0, 0.0, 10.0)
    assert 0.0 <= mid <= 1.0
