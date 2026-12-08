
import numpy as np
import pytest

from src.detection.statistical_signals import (
    calculate_statistical_signals,
)


def test_returns_expected_keys_and_shapes():
    telemetry = np.random.default_rng(42).normal(
        size=(120, 3)
    )

    result = calculate_statistical_signals(
        telemetry,
        window_size=10,
    )

    assert "mean_change" in result
    assert "std_change" in result

    assert result["mean_change"].shape == (120, 3)
    assert result["std_change"].shape == (120, 3)


def test_first_valid_signal_position():
    telemetry = np.random.default_rng(42).normal(
        size=(120, 2)
    )

    result = calculate_statistical_signals(
        telemetry,
        window_size=10,
    )

    # Two complete, non-overlapping windows are needed.
    assert np.isnan(result["mean_change"][:19]).all()
    assert np.isnan(result["std_change"][:19]).all()

    assert np.isfinite(result["mean_change"][19:]).all()
    assert np.isfinite(result["std_change"][19:]).all()


def test_constant_telemetry_has_zero_changes():
    telemetry = np.ones((100, 2))

    result = calculate_statistical_signals(
        telemetry,
        window_size=10,
    )

    np.testing.assert_allclose(
        result["mean_change"][19:],
        0.0,
    )

    np.testing.assert_allclose(
        result["std_change"][19:],
        0.0,
    )


def test_rejects_one_dimensional_input():
    telemetry = np.ones(100)

    with pytest.raises(ValueError):
        calculate_statistical_signals(
            telemetry,
            window_size=10,
        )


def test_rejects_non_finite_values():
    telemetry = np.ones((100, 2))
    telemetry[50, 0] = np.nan

    with pytest.raises(ValueError):
        calculate_statistical_signals(
            telemetry,
            window_size=10,
        )


def test_rejects_insufficient_data():
    telemetry = np.ones((15, 2))

    with pytest.raises(ValueError):
        calculate_statistical_signals(
            telemetry,
            window_size=10,
        )
