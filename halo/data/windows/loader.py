"""
HALO dataset loader — import this in your training script.
Usage:
    from halo.data.windows.loader import load_halo
    X_train, X_val, X_test, y_val, y_test, scaler = load_halo(station=10002, W=24)
"""
import os, pickle
import numpy as np

_BASE = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))

def _p(name):
    return os.path.join(_BASE, "windows", name)

def load_halo(station: int = 10002, W: int = 24):
    """
    Load scaled window arrays for one station.

    Parameters
    ----------
    station : int   — 10002 or 10003
    W       : int   — 24 or 48

    Returns
    -------
    X_train : ndarray (N_train, W, 2)  float32 — normal train windows only
    X_val   : ndarray (N_val,   W, 2)  float32
    X_test  : ndarray (N_test,  W, 2)  float32
    y_val   : ndarray (N_val,)         int8   — 0=normal 1=event
    y_test  : ndarray (N_test,)        int8
    scaler  : fitted sklearn StandardScaler
    meta    : dict with end_timestamp and is_normal_window for each split
    """
    s = station
    train = np.load(_p(f"station_{s}_train_normal_W{W}.npz"), allow_pickle=True)
    val   = np.load(_p(f"station_{s}_val_W{W}.npz"),          allow_pickle=True)
    test  = np.load(_p(f"station_{s}_test_W{W}.npz"),         allow_pickle=True)

    with open(_p(f"scaler_{s}.pkl"), "rb") as f:
        scaler = pickle.load(f)

    meta = {
        "train_end_timestamp": train["end_timestamp"],
        "val_end_timestamp":   val["end_timestamp"],
        "test_end_timestamp":  test["end_timestamp"],
        "val_is_normal":       val["is_normal_window"],
        "test_is_normal":      test["is_normal_window"],
    }

    return (train["X"], val["X"], test["X"],
            val["y_window"], test["y_window"],
            scaler, meta)

def load_synthetic(station: int = 10002, W: int = 24, kind: str = "headline"):
    """
    Load synthetic test set.
    kind = 'headline' (spike, rapid_rise, level_shift)
          'hard'      (flatline, flat_high)
    """
    s = station
    if kind == "headline":
        fp = _p(f"station_{s}_test_synthetic_W{W}.npz")
    else:
        fp = _p(f"station_{s}_test_synthetic_hard.npz")
    a = np.load(fp, allow_pickle=True)
    return a["X"], a["y_window"], a["anomaly_type"], a.get("magnitude", None)
