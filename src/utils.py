import tensorflow as tf
import numpy as np
import random
import os

def set_seed(seed=42):
    """
    Sets the random seed for reproducibility across multiple libraries.
    """
    tf.random.set_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Random seed set to {seed} for strict reproducibility.")
