"""Verify exact Student t reuse without retaining run observations."""

from concurrent.futures import ThreadPoolExecutor

from utils.stacking import statistics_summary as summary


def test_reuse_and_eviction_preserve_quantiles():
    cached = summary._summary_quantile
    cached.cache_clear()
    try:
        for df in range(1, 70):
            for probability in (0.95, 0.975):
                assert cached(df, probability) == summary.student_t_critical(df, probability)
        assert cached.cache_info().currsize == 128
        assert cached(1, 0.95) == summary.student_t_critical(1, 0.95)
        prior = cached.cache_info()
        first = summary.calculate_metric_statistics([(4, 1.0), (2, 1.0)], "higher")
        second = summary.calculate_metric_statistics([(4, 0.0), (2, 1.0)], "higher")
        assert first["Best Run"] == first["Worst Run"] == 2
        assert first["95% CI Lower"] == first["95% CI Upper"] == 1.0
        assert second["Mean"] == 0.5 and second["Worst Run"] == 4
        assert cached.cache_info().hits > prior.hits
    finally:
        cached.cache_clear()


def test_concurrent_summaries_match_uncached_reference(monkeypatch):
    groups = [[(i, float(i % 3)) for i in range(n)] for n in range(20)]
    with monkeypatch.context() as patch:
        patch.setattr(summary, "_summary_quantile", summary.student_t_critical)
        reference = [summary.calculate_metric_statistics(group, "lower") for group in groups]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda group: summary.calculate_metric_statistics(group, "lower"), groups * 3))
    assert results == reference * 3
