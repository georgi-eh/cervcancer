"""Neural network models for diagnosis"""

from .classifier import CervicalCancerClassifier, get_classifier
from .unet import UNet, get_unet
from .utils import save_checkpoint, get_device

def create_classifier(model_name='resnet50', num_classes=4, pretrained=True):
    """Factory function to create classifier."""
    return CervicalCancerClassifier(num_classes=num_classes, pretrained=pretrained)

__all__ = [
    'CervicalCancerClassifier', 'get_classifier', 'create_classifier',
    'UNet', 'get_unet',
    'save_checkpoint', 'get_device'
]
