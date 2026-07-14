import torch
import torch.nn as nn
import timm
from pathlib import Path

def get_age_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    """
    Recreates the InceptionNeXt architecture and loads the best_model.pth weights.
    """
    # Recreate the model using timm exactly as done in train.py (inception_next_tiny with 1 class)
    model = timm.create_model(
        "inception_next_tiny",
        pretrained=False,
        num_classes=1
    )
    
    # Load the checkpoint
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    
    # Standardize the state dict key names (remove 'module.' if it was saved by DataParallel)
    clean_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith("module.") else k
        clean_state_dict[name] = v
        
    model.load_state_dict(clean_state_dict)
    model.to(device)
    model.eval()
    return model
