def get_time_of_day():
    import time
    return {"hour": time.localtime().tm_hour}

def extract_features(frame=None):
    if frame is None:
        return {}
    import numpy as np
    arr = np.asarray(frame, dtype=np.float32)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "max": float(arr.max()),
        "min": float(arr.min()),
        "shape": arr.shape,
    }
