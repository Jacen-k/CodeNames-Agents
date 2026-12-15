import os
import numpy as np
from gensim.models import KeyedVectors

def load_func():

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vectors.kv")
    kv = KeyedVectors.load(path, mmap="r")
    unit = np.asarray(kv.vectors, dtype=np.float32)
    unit = unit / np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-9)
    return kv, unit