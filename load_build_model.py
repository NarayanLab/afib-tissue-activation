import logging
import pickle

from keras import Model, initializers, layers, metrics
import numpy as np
from tensorflow import keras
logger = logging.getLogger(__name__)

def build_model(sampling_freq: int, num_feats: int) -> keras.Model:
    """
    Defines and compiles hard-coded model based on sampling frequency and
    number of features

        Parameters:
                sampling_freq (int): sampling frequency in samples/sec
                num_feats (int): number of features

        Returns:
                model (keras.model): compiled model artifact
    """
    # Initialize bias based on class imbalance
    #   300 / 3700 is the ratio of positive / negative class
    output_bias = initializers.Constant(np.log([300 / 3700]))

    # Input layer
    inputs = layers.Input(shape=(int(4000 * (sampling_freq / 1000)),
                                 num_feats))

    # Convolutional layer
    conv1 = layers.Conv1D(32, kernel_size=20, padding='same',
                          activation='relu')(inputs)

    # MaxPool layer and flatten output
    maxpool = layers.MaxPooling1D(2, 1, padding='same')(conv1)
    output1 = layers.Dense(3, activation='relu')(maxpool)

    # Recurrent layer
    output2 = layers.Bidirectional(layers.GRU(4, return_sequences=True, dropout=0.2))(output1)
    output5 = layers.Dense(16, activation='relu')(output2)

    # Final dense layer
    output6 = layers.Dense(1, activation='sigmoid',
                           bias_initializer=output_bias)(output5)

    # Reshape final output
    output7 = layers.Reshape((int(4000 * (sampling_freq / 1000)),))(output6)

    # Compile model
    model = Model(inputs=inputs, outputs=output7)
    model.compile(loss="binary_crossentropy",
                  optimizer="adam",
                  metrics=[metrics.AUC(), 'acc'])

    return model


def load_intermediate_weights(model, weights_path):
    """
    Loads weights from a checkpoints file into an already compiled model

        Parameters:
                model (keras.model): compiled model
                weights_path (str): path to weights file

        Returns:
                model (keras.model): trained model artifact

    """
    model.load_weights(weights_path)
    return model

def load_model(rnn_model_info_path: str, rnn_weights_path: str, secondary_model_path: str):
    """
    Loads model from config file.

    Args:
        model_path (str): path to model object
        model_info_path (str): path to model information
        weights_path (str): path to weights file

    Returns:
        model (obj): Model object
        model_info (dict): model settings
        secondary_model (obj): Secondary model object
    """
    # Load model information
    with open(rnn_model_info_path, "rb") as f:
        model_info = pickle.load(f)
    # Build and load model
    model = build_model(1000, len(model_info["features_list"]))
    model = load_intermediate_weights(model,rnn_weights_path)

    with open(secondary_model_path, "rb") as f:
        secondary_model = pickle.load(f)

    return model, model_info, secondary_model