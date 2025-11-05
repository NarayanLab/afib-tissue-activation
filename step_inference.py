from tensorflow import keras


def step_inference(features, model, model_info, secondary_model):
    """
    Model makes prediction based on input features.

    Args:
        features (ndarray): feature array
        model (obj): ML model object
        model_info (dict): model information
        secondary_model (obj): secondary model
    Returns:
        predictions (2d array): ML prediction output
    """

    rnn_predictions = model.predict(features)

    model_part = keras.Model(
        inputs=model.input, outputs=model.get_layer("dense_1").output
    )

    secondary_feats = model_part(features).numpy()

    last_layer_size = model.get_layer("dense_1").output.shape[2]
    predictions = secondary_model.predict_proba(
        secondary_feats.reshape(-1, last_layer_size)
    )[:, 1].reshape(-1, int(model_info["sampling_freq"]) * 4)

    return predictions, rnn_predictions
