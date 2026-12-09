from backend.app.api.v1.risk_research import _exact_coverage_diagnostic


def test_exact_coverage_handles_zero_var99_exceptions_without_asymptotic_false_alarm():
    result = _exact_coverage_diagnostic(0, 372, 0.01)

    assert abs(result["exact_binomial_p_value"] - 0.0591859422088421) < 1e-12
    assert result["finite_sample_reject_5pct"] is False
    assert result["exception_rate_ci_95_lower"] == 0.0
    assert abs(result["exception_rate_ci_95_upper"] - 0.009867337809714036) < 1e-12


def test_exact_coverage_rejects_material_undercoverage():
    result = _exact_coverage_diagnostic(12, 372, 0.01)

    assert result["finite_sample_reject_5pct"] is True
    assert result["exact_binomial_p_value"] < 0.05


def test_exact_coverage_validates_counts():
    try:
        _exact_coverage_diagnostic(4, 3, 0.01)
    except ValueError as exc:
        assert "Invalid exception count" in str(exc)
    else:
        raise AssertionError("Invalid exception counts must be rejected.")
