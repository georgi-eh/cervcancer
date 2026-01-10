"""
Utility functions for model management.
"""
import torch
import os
from pathlib import Path


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        loss: Current loss
        filepath: Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(model, optimizer, filepath, device='cpu'):
    """
    Load model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        filepath: Path to checkpoint
        device: Device to load model to
    
    Returns:
        tuple: (epoch, loss)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")
    
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', 0.0)
    
    print(f"Checkpoint loaded from {filepath} (epoch {epoch})")
    return epoch, loss


def load_weights(model, filepath, device='cpu', strict=True):
    """
    Load model weights only (no optimizer state).
    
    Args:
        model: PyTorch model
        filepath: Path to weights file
        device: Device to load model to
        strict: Whether to strictly enforce matching keys
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Weights file not found: {filepath}")
    
    state_dict = torch.load(filepath, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    
    model.load_state_dict(state_dict, strict=strict)
    print(f"Weights loaded from {filepath}")


def count_parameters(model):
    """
    Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
    
    Returns:
        int: Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def freeze_layers(model, freeze_until=None):
    """
    Freeze model layers for transfer learning.
    
    Args:
        model: PyTorch model
        freeze_until: Layer name to freeze until (None = freeze all)
    """
    freeze = True
    for name, param in model.named_parameters():
        if freeze_until and freeze_until in name:
            freeze = False
        param.requires_grad = not freeze
    
    trainable = count_parameters(model)
    total = sum(p.numel() for p in model.parameters())
    print(f"Frozen layers. Trainable: {trainable:,} / {total:,} parameters")


def get_device(prefer_gpu=True):
    """
    Get the best available device.
    
    Args:
        prefer_gpu: Whether to prefer GPU over CPU
    
    Returns:
        torch.device: Device to use
    """
    if prefer_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    
    return device


def model_summary(model, input_size=(1, 3, 224, 224)):
    """
    Print a summary of the model architecture.
    
    Args:
        model: PyTorch model
        input_size: Input tensor size (batch, channels, height, width)
    """
    print(f"\nModel: {model.__class__.__name__}")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"\nArchitecture:")
    print(model)
    
    # Try to get output shape
    try:
        device = next(model.parameters()).device
        x = torch.randn(input_size).to(device)
        model.eval()
        with torch.no_grad():
            output = model(x)
            if isinstance(output, tuple):
                output = output[0]
            print(f"\nInput shape: {list(x.shape)}")
            print(f"Output shape: {list(output.shape)}")
    except Exception as e:
        print(f"\nCould not determine output shape: {e}")
