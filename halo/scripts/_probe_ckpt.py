import torch, os, sys

sys.path.insert(0, r"F:\MINOR PROJECT\halo\scripts")
from train_lstm_ae import HALOLSTMAutoencoder
import inspect
print("HALOLSTMAutoencoder signature:", inspect.signature(HALOLSTMAutoencoder.__init__))

ckpt_path = r"F:\MINOR PROJECT\halo\checkpoints\W48\checkpoint_best.pt"
state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
print("Checkpoint type:", type(state))
if isinstance(state, dict):
    print("Top-level keys:", list(state.keys())[:10])
    # find model state dict
    if "model_state_dict" in state:
        msd = state["model_state_dict"]
    else:
        msd = state
    print("Model state dict keys (first 5):", list(msd.keys())[:5])
