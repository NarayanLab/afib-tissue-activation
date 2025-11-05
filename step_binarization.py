import numpy as np

def step_binarization(refractory_period, threshold, sampling_freq, predictions):
    """
    Binarizes ML prediction output based on threshold and refractory period.

    Args:
        refractory_period (int): refractory period
        threshold (float): threshold
        sampling_freq (int): sampling frequency
        predictions (2d array): ML prediction output

    Returns:
        y_bin (array): Binary signal indicating for each
            time step whether it's an activation or not.
    """
    y_bin = np.apply_along_axis(binarize_prediction, 1,
                                predictions,
                                threshold,
                                refractory_period,
                                sampling_freq)

    return y_bin

def binarize_prediction(prediction, threshold, refractory_period, sampling_freq):
    """
    Binarizes ML prediction output based on threshold and refractory period.

    Args:
        prediction (ndarray): ML prediction output
        threshold (float): threshold
        refractory_period (int): refractory period
        sampling_freq (int): sampling frequency
    """
    return NotImplementedError("binarize_prediction not implemented")