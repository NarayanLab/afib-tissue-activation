"""comap_wrapper.py: Wrapper for comap inference"""
import logging
import warnings
from scipy.sparse import coo_matrix

from load_build_model import load_model
from step_binarization import step_binarization
from step_features import step_features
from step_inference import step_inference
logger = logging.getLogger(__name__)



def stage_coMAP(epoch_data, model_info_path:str, rnn_weights_path:str, secondary_model_path:str, refractory_period:int):
    """
        Performs rMAP inference, signal quality, and activation
            binarization for the given EGM signal.

    Args:
        epoch_data (ndarray): epoch data
        model_info_path (str): path to model information
        rnn_weights_path (str): path to RNN weights
        secondary_model_path (str): path to secondary model
        refractory_period (int): refractory period
    Returns:
        predictions (2d array): ML prediction output
    """

    ############################################
    ## Load Model
    ############################################
    logger.info("Loading model")

    model, model_info, secondary_model = load_model(model_info_path, rnn_weights_path, secondary_model_path)

    ############################################
    ## rMAP: Feature Generation
    ############################################
    logger.info("Feature generation")

    features = step_features(
        epoch_data,
        model_info,
    )

    ############################################
    ## rMAP: Inference
    ############################################
    logger.info("Inference")
    warnings.filterwarnings("ignore")

    predictions, _ = step_inference(features,
                                                    model,
                                                    model_info,
                                                    secondary_model)

    ############################################
    ## coMAP: Binarization
    ############################################
    logger.info("Binarization")

    y_bin = step_binarization(
        refractory_period,
        model_info["threshold"],
        model_info["sampling_freq"],
        predictions
    )

    return predictions, coo_matrix(y_bin)
