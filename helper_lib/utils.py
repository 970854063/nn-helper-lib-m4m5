import torch
import random
import numpy as np


def save_model(model, path: str = "model.pth"):
    torch.save(model.state_dict(), path)


def load_model(model, path: str):
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    return model


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
