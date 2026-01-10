"""
Data augmentation transforms for medical images.
"""
import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms


class RandomRotate:
    """Randomly rotate image by 90, 180, or 270 degrees."""
    
    def __init__(self, angles=[0, 90, 180, 270]):
        self.angles = angles
    
    def __call__(self, image):
        angle = np.random.choice(self.angles)
        if angle == 0:
            return image
        
        if isinstance(image, Image.Image):
            return image.rotate(angle, expand=True)
        else:
            # NumPy array
            k = angle // 90
            return np.rot90(image, k)


class RandomFlip:
    """Randomly flip image horizontally and/or vertically."""
    
    def __init__(self, h_prob=0.5, v_prob=0.5):
        self.h_prob = h_prob
        self.v_prob = v_prob
    
    def __call__(self, image):
        if isinstance(image, Image.Image):
            if np.random.random() < self.h_prob:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
            if np.random.random() < self.v_prob:
                image = image.transpose(Image.FLIP_TOP_BOTTOM)
        else:
            # NumPy array
            if np.random.random() < self.h_prob:
                image = np.fliplr(image)
            if np.random.random() < self.v_prob:
                image = np.flipud(image)
        
        return image


class RandomBrightness:
    """Randomly adjust brightness."""
    
    def __init__(self, factor_range=(0.8, 1.2)):
        self.factor_range = factor_range
    
    def __call__(self, image):
        factor = np.random.uniform(*self.factor_range)
        
        if isinstance(image, Image.Image):
            enhancer = transforms.ColorJitter(brightness=factor)
            return enhancer(image)
        else:
            # NumPy array
            image = image.astype(np.float32)
            image = image * factor
            image = np.clip(image, 0, 255).astype(np.uint8)
            return image


class RandomContrast:
    """Randomly adjust contrast."""
    
    def __init__(self, factor_range=(0.8, 1.2)):
        self.factor_range = factor_range
    
    def __call__(self, image):
        factor = np.random.uniform(*self.factor_range)
        
        if isinstance(image, Image.Image):
            enhancer = transforms.ColorJitter(contrast=factor)
            return enhancer(image)
        else:
            # NumPy array
            mean = image.mean()
            image = image.astype(np.float32)
            image = (image - mean) * factor + mean
            image = np.clip(image, 0, 255).astype(np.uint8)
            return image


class RandomGaussianNoise:
    """Add random Gaussian noise."""
    
    def __init__(self, mean=0, std=10):
        self.mean = mean
        self.std = std
    
    def __call__(self, image):
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        noise = np.random.normal(self.mean, self.std, image.shape)
        noisy = image.astype(np.float32) + noise
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        
        return noisy


class RandomElasticDeformation:
    """Apply random elastic deformation."""
    
    def __init__(self, alpha=50, sigma=5, alpha_affine=10):
        self.alpha = alpha
        self.sigma = sigma
        self.alpha_affine = alpha_affine
    
    def __call__(self, image):
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        shape = image.shape[:2]
        
        # Random affine
        center = np.array(shape) / 2
        angle = np.random.uniform(-self.alpha_affine, self.alpha_affine)
        
        # Generate displacement fields
        dx = np.random.uniform(-1, 1, shape) * self.alpha
        dy = np.random.uniform(-1, 1, shape) * self.alpha
        
        # Smooth the fields
        dx = cv2.GaussianBlur(dx, (0, 0), self.sigma)
        dy = cv2.GaussianBlur(dy, (0, 0), self.sigma)
        
        # Create meshgrid
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        
        # Apply displacement
        indices = (y + dy).astype(np.float32), (x + dx).astype(np.float32)
        
        # Remap image
        distorted = cv2.remap(
            image, 
            indices[1], 
            indices[0],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )
        
        return distorted


def get_training_transforms(image_size=(224, 224)):
    """
    Get training data augmentation pipeline.
    
    Args:
        image_size: Target image size
    
    Returns:
        torchvision.transforms.Compose: Transform pipeline
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        RandomFlip(h_prob=0.5, v_prob=0.5),
        RandomRotate(angles=[0, 90, 180, 270]),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def get_validation_transforms(image_size=(224, 224)):
    """
    Get validation/inference data pipeline (no augmentation).
    
    Args:
        image_size: Target image size
    
    Returns:
        torchvision.transforms.Compose: Transform pipeline
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def get_segmentation_transforms(image_size=(256, 256)):
    """
    Get transforms for segmentation tasks (image and mask).
    
    Args:
        image_size: Target image size
    
    Returns:
        dict: Dictionary with 'image' and 'mask' transforms
    """
    image_transform = transforms.Compose([
        transforms.Resize(image_size),
        RandomFlip(h_prob=0.5, v_prob=0.5),
        RandomRotate(angles=[0, 90, 180, 270]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    mask_transform = transforms.Compose([
        transforms.Resize(image_size),
        RandomFlip(h_prob=0.5, v_prob=0.5),
        RandomRotate(angles=[0, 90, 180, 270]),
        transforms.ToTensor(),
    ])
    
    return {'image': image_transform, 'mask': mask_transform}
