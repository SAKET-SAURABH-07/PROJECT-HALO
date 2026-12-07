"""
PROJECT HALO - Real-Time LSTM Autoencoder Telemetry Inference Engine
===================================================================
Loads existing trained checkpoints without retraining.
Maintains a rolling temporal window, applies exact feature normalization,
and executes real PyTorch forward passes to compute MSE and Anomaly Index.
"""

import os
import sys
import pickle
import numpy as np
import torch
from collections import deque

BASE_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from train_lstm_ae import HALOLSTMAutoencoder

# Calibrated validation thresholds for Station 10002 (W=48)
TAU_P99  = 0.0023615
TAU_P995 = 0.0033100
TAU_P999 = 0.0062400

# Scaler values from scaler_10002.pkl
MEAN_LEVEL = 0.5360616
SCALE_LEVEL = 0.18696671


class HALOInferenceEngine:
    def __init__(self, checkpoint_path=None, scaler_path=None, W=48, input_dim=2, latent_dim=32):
        self.W = W
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        if checkpoint_path is None:
            checkpoint_path = os.path.join(BASE_DIR, "checkpoints", "W48", "checkpoint_best.pt")
        if scaler_path is None:
            scaler_path = os.path.join(BASE_DIR, "data", "windows", "scaler_10002.pkl")

        self.checkpoint_path = checkpoint_path
        self.scaler_path = scaler_path

        # Load Scaler
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)
        self.mean_level = float(self.scaler.mean_[0])
        self.scale_level = float(self.scaler.scale_[0])

        # Load PyTorch Model
        self.model = HALOLSTMAutoencoder(input_dim=input_dim, latent_dim=latent_dim, W=W, dropout_rate=0.1)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.tau = TAU_P99

        # Station-specific calibrated thresholds dictionary
        self.cwc_thresholds = {
            "adityapur": 0.018270,
            "ghatsila": 0.022183,
            "muri": 0.139247,
            "gopiballavpur": 0.082200,
            "jamshedpur": 0.016474,
            "jamsholaghat": 0.005748,
            "rajghat": 0.000620,
            "govindpur": 0.048043,
            "govindpur_nh5_road_bridge": 0.048043
        }

        # Rolling buffers
        self.raw_levels = deque(maxlen=self.W)
        self.scaled_windows = deque(maxlen=self.W)
        self.prev_raw_level = None

    def load_stream_config(self, stream_name: str):
        """
        Dynamically configures scaler, weights, and decision threshold for the chosen stream.
        Maintains complete backward compatibility with CAMELS-GB Station 10002.
        """
        if stream_name.startswith("cwc_"):
            slug = stream_name.replace("cwc_", "")
            if slug == "govindpur":
                slug = "govindpur_nh5_road_bridge"
            scaler_path = os.path.join(BASE_DIR, "data", "windows", f"scaler_cwc_{slug}.pkl")
            ckpt_path = os.path.join(BASE_DIR, "checkpoints", "cwc", f"checkpoint_cwc_{slug}_finetuned.pt")
            
            if os.path.exists(scaler_path) and os.path.exists(ckpt_path):
                with open(scaler_path, "rb") as f:
                    self.scaler = pickle.load(f)
                self.mean_level = float(self.scaler.mean_[0])
                self.scale_level = float(self.scaler.scale_[0])
                
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                self.model.load_state_dict(ckpt["model_state_dict"])
                self.model.eval()
                
                self.checkpoint_path = ckpt_path
                self.scaler_path = scaler_path
                self.tau = self.cwc_thresholds.get(slug, 0.010)
                self.reset()
                return

        # Default back to CAMELS-GB Station 10002
        self.checkpoint_path = os.path.join(BASE_DIR, "checkpoints", "W48", "checkpoint_best.pt")
        self.scaler_path = os.path.join(BASE_DIR, "data", "windows", "scaler_10002.pkl")
        with open(self.scaler_path, "rb") as f:
            self.scaler = pickle.load(f)
        self.mean_level = float(self.scaler.mean_[0])
        self.scale_level = float(self.scaler.scale_[0])
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.tau = TAU_P99
        self.reset()

    def reset(self):
        self.raw_levels.clear()
        self.scaled_windows.clear()
        self.prev_raw_level = None

    def prefill_from_series(self, levels_array):
        """Prefill buffer with up to W-1 samples so first live step immediately triggers inference."""
        self.reset()
        for lvl in levels_array[-self.W:]:
            self.push_raw_level(float(lvl))

    def push_raw_level(self, level):
        """Processes a single hourly stage reading and updates the rolling buffer."""
        if self.prev_raw_level is None:
            roc = 0.0
        else:
            roc = level - self.prev_raw_level
        self.prev_raw_level = level

        # Exact scaling:
        # Channel 0: (level - mean) / scale
        # Channel 1: roc / scale
        lvl_sc = (level - self.mean_level) / self.scale_level
        roc_sc = roc / self.scale_level

        if self.input_dim == 2:
            feat = [lvl_sc, roc_sc]
        else:
            feat = [lvl_sc]

        self.raw_levels.append(level)
        self.scaled_windows.append(feat)
        return roc

    def step(self, level, timestamp=""):
        """Feed a new hourly observation, execute PyTorch inference, and return telemetry metrics."""
        roc = self.push_raw_level(level)

        # If buffer is still warming up (< W samples)
        if len(self.scaled_windows) < self.W:
            return {
                "timestamp": timestamp,
                "water_level": round(level, 3),
                "rate_of_change": round(roc, 3),
                "reconstructed_level": round(level, 3),
                "mse": 0.0,
                "anomaly_index": 0.0,
                "warning_level": "NORMAL",
                "tau_threshold": self.tau,
                "is_alert": False,
                "buffer_filled": len(self.scaled_windows),
                "buffer_required": self.W,
                "ai_diagnosis": f"Initializing neural context buffer ({len(self.scaled_windows)}/{self.W} hours loaded)."
            }

        # Form tensor (1, W, D)
        arr = np.array(self.scaled_windows, dtype=np.float32).reshape(1, self.W, self.input_dim)
        tensor = torch.from_numpy(arr)

        with torch.no_grad():
            rec_tensor = self.model(tensor)
            # Window MSE
            err_matrix = ((rec_tensor - tensor) ** 2).squeeze(0).numpy()
            mse = float(err_matrix.mean())

            # Unscale reconstructed current level (last time step)
            rec_lvl_sc = float(rec_tensor[0, -1, 0].item())
            rec_level = (rec_lvl_sc * self.scale_level) + self.mean_level

        # Compute Anomaly Index (0.000 to 1.000) using monotonic calibrated sigmoid
        # When mse == tau => index = 0.500
        # When mse << tau => index ~ 0.02 to 0.10
        # When mse >= 2.0*tau => index >= 0.98
        ratio = mse / (self.tau + 1e-9)
        # Sigmoid centered at ratio=1.0 with slope factor 3.5
        anomaly_index = 1.0 / (1.0 + np.exp(-3.5 * (ratio - 1.0)))
        anomaly_index = float(np.clip(anomaly_index, 0.0, 1.0))

        # Dynamic Warning Level
        if mse < 0.5 * self.tau:
            warning_level = "NORMAL"
            is_alert = False
        elif mse < 1.0 * self.tau:
            warning_level = "LOW"
            is_alert = False
        elif mse < 2.0 * self.tau:
            warning_level = "MODERATE"
            is_alert = True
        elif mse < 4.0 * self.tau:
            warning_level = "HIGH"
            is_alert = True
        else:
            warning_level = "CRITICAL"
            is_alert = True

        # AI Hydro-Assistant Clinical Diagnosis
        if warning_level == "NORMAL":
            ai_diagnosis = f"Nominal hydrological equilibrium. Stage at {level:.2f} m with routine baseflow dynamics."
        elif warning_level == "LOW":
            ai_diagnosis = f"Minor kinetic variance observed (Δh = {roc:+.2f} m/h). Error within standard tolerance."
        elif warning_level == "MODERATE":
            ai_diagnosis = f"Advisory Warning: Hydrometric deviation detected. MSE ({mse:.5f}) exceeded validation baseline τ."
        elif warning_level == "HIGH":
            ai_diagnosis = f"High-Water Alert: Substantial flood runoff surge in progress! Stage {level:.2f} m rising rapidly."
        else:
            ai_diagnosis = f"CRITICAL ANOMALY ALERT: Severe non-physical spike or catastrophic flood wave detected!"

        # Build recent history arrays for the frontend hydrograph canvas
        recent_actual = [round(float(v), 3) for v in self.raw_levels]

        # Unscale all reconstructed steps for the hydrograph twin trace
        rec_arr = rec_tensor[0, :, 0].numpy()  # shape (W,)
        recent_reconstructed = [round(float(v) * self.scale_level + self.mean_level, 3) for v in rec_arr]

        return {
            "timestamp": timestamp,
            "water_level": round(level, 3),
            "rate_of_change": round(roc, 3),
            "reconstructed_level": round(rec_level, 3),
            "mse": float(mse),
            "mse_formatted": f"{mse:.6f}",
            "anomaly_index": round(anomaly_index, 3),
            "warning_level": warning_level,
            "tau_threshold": self.tau,
            "is_alert": is_alert,
            "buffer_filled": self.W,
            "buffer_required": self.W,
            "ai_diagnosis": ai_diagnosis,
            "recent_actual": recent_actual,
            "recent_reconstructed": recent_reconstructed
        }
