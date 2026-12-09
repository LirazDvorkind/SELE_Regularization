"""Turning an ELE measurement and the wafer's doping into network input.

Shared by training and inference on purpose: a mismatch between the two is silent and would
look like a badly trained network rather than a bug.

Why the amplitude is split off. Across the training set the overall ELE level spans several
decades, while within a single curve the variation across wavelength is only a factor of a
few. Those are two very different quantities. Standardizing each wavelength channel
independently would rescale the near-flat channels enormously and hand the network mostly
amplified rounding. Taking a log turns the amplitude spread into an additive offset, and
subtracting it leaves a shape the network can read on its own terms.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from numpy.typing import NDArray

INPUT_MODES = ("log_amplitude_shape", "log_standardized")


def _log_ele(ele: NDArray[np.float64]) -> NDArray[np.float64]:
    ele = np.atleast_2d(np.asarray(ele, dtype=np.float64))
    if np.any(ele <= 0):
        raise ValueError("ELE must be strictly positive to take a logarithm")
    return np.log10(ele)


def ele_features(ele: NDArray[np.float64], input_mode: str) -> NDArray[np.float64]:
    log_ele = _log_ele(ele)
    if input_mode == "log_amplitude_shape":
        amplitude = log_ele.mean(axis=1, keepdims=True)
        return np.concatenate([amplitude, log_ele - amplitude], axis=1)
    if input_mode == "log_standardized":
        return log_ele
    raise ValueError(f"unknown input_mode {input_mode!r}, expected one of {INPUT_MODES}")


def raw_features(
        ele: NDArray[np.float64],
        doping: NDArray[np.float64],
        input_mode: str,
) -> NDArray[np.float64]:
    """Pre-standardization features, ``(n, input_dim)``: the ELE features, then log10 doping."""
    ele_part = ele_features(ele, input_mode)
    log_doping = np.log10(np.asarray(doping, dtype=np.float64)).reshape(-1, 1)
    log_doping = np.broadcast_to(log_doping, (ele_part.shape[0], 1))
    return np.concatenate([ele_part, log_doping], axis=1)


def fit_input_stats(
        ele: NDArray[np.float64],
        doping: NDArray[np.float64],
        input_mode: str,
) -> Dict[str, NDArray[np.float64]]:
    features = raw_features(ele, doping, input_mode)
    std = features.std(axis=0)
    # A channel with no variation carries no information; leaving its std at zero would turn
    # the standardization into a division by zero.
    std = np.where(std < 1e-12, 1.0, std)
    return {"mean": features.mean(axis=0), "std": std}


def transform(
        ele: NDArray[np.float64],
        doping: NDArray[np.float64],
        input_mode: str,
        stats: Dict[str, NDArray[np.float64]],
) -> NDArray[np.float64]:
    features = raw_features(ele, doping, input_mode)
    return (features - np.asarray(stats["mean"])) / np.asarray(stats["std"])


def transform_ele(
        ele: NDArray[np.float64],
        input_mode: str,
        stats: Dict[str, NDArray[np.float64]],
) -> NDArray[np.float64]:
    """The ELE columns of ``transform`` alone, for checks that must not depend on the doping."""
    features = ele_features(ele, input_mode)
    return (features - np.asarray(stats["mean"])[:-1]) / np.asarray(stats["std"])[:-1]


def doping_noise_std(stats: Dict[str, NDArray[np.float64]], sigma_decades: float) -> float:
    """``sigma_decades`` of doping error, in the standardized units of the doping column."""
    return sigma_decades / float(np.asarray(stats["std"])[-1])


def input_dim(n_wavelengths: int, input_mode: str) -> int:
    ele_dim = n_wavelengths + 1 if input_mode == "log_amplitude_shape" else n_wavelengths
    return ele_dim + 1


def describe(ele: NDArray[np.float64]) -> Tuple[float, float]:
    """``(amplitude spread, shape spread)`` in decades -- a quick check on a new dataset."""
    log_ele = _log_ele(ele)
    amplitude = log_ele.mean(axis=1, keepdims=True)
    shape = log_ele - amplitude
    return float(np.ptp(amplitude)), float(np.ptp(shape))
