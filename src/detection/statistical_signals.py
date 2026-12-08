
import numpy as np
import pandas as pd


def calculate_statistical_signals(
    telemetry,
    window_size=30
):
    """
    Calculate rolling mean and standard deviation
    changes for multivariate telemetry.

    Parameters
    ----------
    telemetry : numpy array
        Shape: (timesteps, features)

    window_size : int
        Number of timesteps in each rolling window.

    Returns
    -------
    dictionary containing:
        mean_change
        std_change
    """

    telemetry = np.asarray(
        telemetry,
        dtype=np.float64
    )

    if telemetry.ndim != 2:
        raise ValueError(
            "Telemetry must have shape (timesteps, features)"
        )

    if len(telemetry) < 2 * window_size:
        raise ValueError(
            "Not enough telemetry for two complete windows"
        )

    if not np.isfinite(telemetry).all():
        raise ValueError(
            "Telemetry contains NaN or infinite values"
        )

    df = pd.DataFrame(telemetry)

    rolling_mean = df.rolling(
        window=window_size
    ).mean()

    rolling_std = df.rolling(
        window=window_size
    ).std(ddof=0)

    previous_mean = rolling_mean.shift(
        window_size
    )

    previous_std = rolling_std.shift(
        window_size
    )

    mean_change = (
        rolling_mean - previous_mean
    ).abs()

    std_change = (
        rolling_std - previous_std
    ).abs()

    return {
        "mean_change": mean_change.to_numpy(),
        "std_change": std_change.to_numpy()
    }
