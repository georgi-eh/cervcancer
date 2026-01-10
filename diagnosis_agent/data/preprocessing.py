"""
Image preprocessing utilities for medical images.
"""
import cv2
import numpy as np
from PIL import Image
import torch


def load_image(image_path):
    """
    Load an image from file.
    
    Args:
        image_path: Path to image file
    
    Returns:
        numpy.ndarray: Image in RGB format
    """
    image = Image.open(image_path).convert('RGB')
    return np.array(image)


def resize_image(image, target_size=(224, 224)):
    """
    Resize image to target size.
    
    Args:
        image: Input image (numpy array or PIL Image)
        target_size: Target size (width, height)
    
    Returns:
        numpy.ndarray: Resized image
    """
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    return cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)


def normalize_image(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    Normalize image using mean and std (ImageNet defaults).
    
    Args:
        image: Input image (numpy array, values 0-255)
        mean: Mean values for each channel
        std: Std values for each channel
    
    Returns:
        numpy.ndarray: Normalized image
    """
    # Convert to float and scale to [0, 1]
    image = image.astype(np.float32) / 255.0
    
    # Normalize
    mean = np.array(mean, dtype=np.float32)
    std = np.array(std, dtype=np.float32)
    image = (image - mean) / std
    
    return image


def denormalize_image(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    Denormalize image (reverse of normalize_image).
    
    Args:
        image: Normalized image
        mean: Mean values used for normalization
        std: Std values used for normalization
    
    Returns:
        numpy.ndarray: Denormalized image (0-255)
    """
    mean = np.array(mean, dtype=np.float32)
    std = np.array(std, dtype=np.float32)
    image = (image * std) + mean
    image = (image * 255.0).clip(0, 255).astype(np.uint8)
    return image


def preprocess_for_model(image, target_size=(224, 224), mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225]):
    """
    Complete preprocessing pipeline for model input.
    
    Args:
        image: Input image (path, PIL Image, or numpy array)
        target_size: Target size for resizing
        mean: Mean for normalization
        std: Std for normalization
    
    Returns:
        torch.Tensor: Preprocessed image ready for model (1, C, H, W)
    """
    # Load image if path is provided
    if isinstance(image, str):
        image = load_image(image)
    elif isinstance(image, Image.Image):
        image = np.array(image)
    
    # Resize
    image = resize_image(image, target_size)
    
    # Normalize
    image = normalize_image(image, mean, std)
    
    # Convert to tensor (H, W, C) -> (C, H, W)
    image = torch.from_numpy(image).permute(2, 0, 1).float()
    
    # Add batch dimension
    image = image.unsqueeze(0)
    
    return image


def enhance_contrast(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).
    
    Args:
        image: Input image (numpy array)
        clip_limit: Threshold for contrast limiting
        tile_grid_size: Size of grid for histogram equalization
    
    Returns:
        numpy.ndarray: Contrast-enhanced image
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l = clahe.apply(l)
    
    # Merge channels and convert back to RGB
    lab = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    
    return enhanced


def remove_background(image, threshold=10):
    """
    Remove dark background from medical images.
    
    Args:
        image: Input image (numpy array)
        threshold: Threshold for background detection
    
    Returns:
        numpy.ndarray: Image with background removed
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Threshold to create mask
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    
    # Apply mask
    result = image.copy()
    result[mask == 0] = 0
    
    return result


def stain_normalization(image, target_mean=[0.6, 0.4, 0.6]):
    """
    Simple stain normalization for histopathology images.
    
    Args:
        image: Input image (numpy array, 0-255)
        target_mean: Target mean values for normalization
    
    Returns:
        numpy.ndarray: Stain-normalized image
    """
    # Convert to float
    image = image.astype(np.float32) / 255.0
    
    # Calculate mean for each channel
    current_mean = image.mean(axis=(0, 1))
    
    # Adjust to target mean
    target_mean = np.array(target_mean, dtype=np.float32)
    ratio = target_mean / (current_mean + 1e-6)
    normalized = image * ratio
    
    # Clip and convert back
    normalized = (normalized.clip(0, 1) * 255).astype(np.uint8)
    
    return normalized


class ImagePreprocessor:
    """Preprocessor for medical images."""
    
    def __init__(self, target_size=(224, 224), 
                 mean=[0.485, 0.456, 0.406], 
                 std=[0.229, 0.224, 0.225]):
        self.target_size = target_size
        self.mean = mean
        self.std = std
    
    def preprocess(self, image):
        """Preprocess a PIL Image or numpy array."""
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        
        original = image.copy() if isinstance(image, Image.Image) else Image.fromarray(image)
        
        # Resize
        image = image.resize(self.target_size) if isinstance(image, Image.Image) else Image.fromarray(image).resize(self.target_size)
        
        # Convert to tensor
        image_array = np.array(image).astype(np.float32) / 255.0
        image_array = (image_array - np.array(self.mean)) / np.array(self.std)
        tensor = torch.from_numpy(image_array).permute(2, 0, 1).float().unsqueeze(0)
        
        return tensor, original
    
    def preprocess_from_path(self, image_path):
        """Load and preprocess image from file path."""
        image = Image.open(image_path).convert('RGB')
        return self.preprocess(image)
