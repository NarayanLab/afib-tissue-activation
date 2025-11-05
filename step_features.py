def compute_features(epoch_data, features_list, sampling_freq):
    """
    Computes features for model inputs.

    Args:
        epoch_data (ndarray): epoch data
        features_list (list): list of features
        sampling_freq (int): sampling frequency
    """
    return NotImplementedError("compute_features not implemented")

def step_features(epoch_data, model_info):
    """
    Generates features for model inputs.

    Args:
        model_info (dict): model settings
        output_folder (str): folder to save values to

    Returns:
        features (2d array): array of features
    """

    # Pulling features and sampling frequency
    features_list = model_info["features_list"]
    sampling_freq = model_info["sampling_freq"]

    # Feature generation
    features = compute_features(epoch_data, features_list,sampling_freq)

    return features
