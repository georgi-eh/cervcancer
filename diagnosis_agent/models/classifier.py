"""
ResNet-based classifier for cervical cancer risk scoring
"""

import os
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights

from ..config import NUM_CLASSES, RISK_WEIGHTS


class CervicalCancerClassifier(nn.Module):
    """
    ResNet-based classifier for cervical cancer diagnosis
    Outputs risk scores and class probabilities
    """
    
    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        """
        Args:
            num_classes: Number of output classes (4: Normal, LSIL, HSIL, Cancer)
            pretrained: Whether to use ImageNet pretrained weights
        """
        super(CervicalCancerClassifier, self).__init__()
        self.num_classes = num_classes
        
        # Load pretrained ResNet50
        if pretrained:
            # Use weights parameter instead of deprecated pretrained
            self.resnet = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        else:
            self.resnet = models.resnet50(weights=None)
        
        # Replace final fully connected layer
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (B, 3, H, W)
            
        Returns:
            Logits (B, num_classes)
        """
        return self.resnet(x)
    
    def predict_proba(self, x):
        """
        Predict class probabilities
        
        Args:
            x: Input tensor (B, 3, H, W)
            
        Returns:
            Probabilities (B, num_classes)
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
            return probs
    
    def predict_risk_score(self, x):
        """
        Predict risk score (0-100)
        
        Args:
            x: Input tensor (B, 3, H, W)
            
        Returns:
            Risk score (B,)
        """
        probs = self.predict_proba(x)
        
        # Calculate risk score based on class probabilities
        # Risk weights defined in config: Normal=0, LSIL=30, HSIL=70, Cancer=100
        risk_weights = torch.tensor(RISK_WEIGHTS, device=probs.device)
        
        # Weighted sum of probabilities
        risk_scores = torch.sum(probs * risk_weights.unsqueeze(0), dim=1)
        
        return risk_scores
    
    def predict(self, x):
        """
        Predict class labels
        
        Args:
            x: Input tensor (B, 3, H, W)
            
        Returns:
            Class labels (B,)
        """
        with torch.no_grad():
            logits = self.forward(x)
            preds = torch.argmax(logits, dim=1)
            return preds


def get_classifier(num_classes=NUM_CLASSES, pretrained_path=None):
    """
    Get classifier model
    
    Args:
        num_classes: Number of output classes
        pretrained_path: Path to pretrained weights
        
    Returns:
        CervicalCancerClassifier model
    """
    model = CervicalCancerClassifier(num_classes=num_classes, pretrained=True)
    
    if pretrained_path and os.path.exists(pretrained_path):
        try:
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            # Handle both full checkpoint and state_dict only
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print(f"Loaded classifier weights from {pretrained_path}")
        except Exception as e:
            print(f"Warning: Could not load classifier weights: {e}")
    
    return model
