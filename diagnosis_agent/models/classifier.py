"""
Classification models for Bethesda System classification.
Supports ResNet-50 and InceptionV3 architectures.
"""
import torch
import torch.nn as nn
from torchvision import models


class ResNetClassifier(nn.Module):
    """
    ResNet-50 based classifier for cervical cell classification.
    
    Args:
        num_classes (int): Number of output classes (8 for Bethesda System)
        pretrained (bool): Whether to use pretrained ImageNet weights
    """
    
    def __init__(self, num_classes=8, pretrained=True):
        super().__init__()
        self.num_classes = num_classes
        
        # Load pretrained ResNet-50
        self.resnet = models.resnet50(pretrained=pretrained)
        
        # Replace final layer
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(in_features, num_classes)
        
    def forward(self, x):
        return self.resnet(x)
    
    def predict(self, x):
        """Make prediction with softmax"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
        return probs


class InceptionClassifier(nn.Module):
    """
    InceptionV3 based classifier for cervical cell classification.
    
    Args:
        num_classes (int): Number of output classes (8 for Bethesda System)
        pretrained (bool): Whether to use pretrained ImageNet weights
        aux_logits (bool): Whether to use auxiliary logits (for training)
    """
    
    def __init__(self, num_classes=8, pretrained=True, aux_logits=False):
        super().__init__()
        self.num_classes = num_classes
        self.aux_logits = aux_logits
        
        # Load pretrained InceptionV3
        self.inception = models.inception_v3(
            pretrained=pretrained,
            aux_logits=aux_logits
        )
        
        # Replace final layer
        in_features = self.inception.fc.in_features
        self.inception.fc = nn.Linear(in_features, num_classes)
        
        if aux_logits:
            in_features_aux = self.inception.AuxLogits.fc.in_features
            self.inception.AuxLogits.fc = nn.Linear(in_features_aux, num_classes)
    
    def forward(self, x):
        return self.inception(x)
    
    def predict(self, x):
        """Make prediction with softmax"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            # InceptionV3 returns InceptionOutputs during training
            if isinstance(logits, tuple):
                logits = logits[0]
            probs = torch.softmax(logits, dim=1)
        return probs


class EnsembleClassifier(nn.Module):
    """
    Ensemble of multiple classifiers for improved accuracy.
    
    Args:
        models_list (list): List of classifier models
        weights (list): Optional weights for each model
    """
    
    def __init__(self, models_list, weights=None):
        super().__init__()
        self.models = nn.ModuleList(models_list)
        
        if weights is None:
            self.weights = [1.0 / len(models_list)] * len(models_list)
        else:
            assert len(weights) == len(models_list)
            total = sum(weights)
            self.weights = [w / total for w in weights]
    
    def forward(self, x):
        # Not used for ensemble - use predict instead
        raise NotImplementedError("Use predict() method for ensemble")
    
    def predict(self, x):
        """Make ensemble prediction"""
        self.eval()
        with torch.no_grad():
            all_probs = []
            for model in self.models:
                probs = model.predict(x)
                all_probs.append(probs)
            
            # Weighted average of probabilities
            weighted_probs = torch.zeros_like(all_probs[0])
            for prob, weight in zip(all_probs, self.weights):
                weighted_probs += prob * weight
                
        return weighted_probs


def create_classifier(model_name="resnet50", num_classes=8, pretrained=True, **kwargs):
    """
    Factory function to create a classifier.
    
    Args:
        model_name (str): Name of the model ('resnet50' or 'inception_v3')
        num_classes (int): Number of output classes
        pretrained (bool): Whether to use pretrained weights
        **kwargs: Additional model-specific arguments
    
    Returns:
        nn.Module: Classifier model
    """
    if model_name.lower() == "resnet50":
        return ResNetClassifier(num_classes=num_classes, pretrained=pretrained)
    elif model_name.lower() == "inception_v3":
        aux_logits = kwargs.get("aux_logits", False)
        return InceptionClassifier(
            num_classes=num_classes,
            pretrained=pretrained,
            aux_logits=aux_logits
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")
