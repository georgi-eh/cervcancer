"""
Inference pipeline for diagnosis agent.
"""
import torch
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from ..config import BETHESDA_CLASSES, INFERENCE_CONFIG
from ..data.preprocessing import preprocess_for_model


@dataclass
class DiagnosisResult:
    """Container for diagnosis results."""
    image_path: str
    classification: str
    confidence: float
    all_probabilities: np.ndarray
    segmentation_mask: Optional[np.ndarray] = None
    biopsy_recommended: bool = False
    high_risk: bool = False
    regions_of_interest: Optional[list] = None


class InferencePipeline:
    """
    Complete inference pipeline for cervical cancer diagnosis.
    
    Args:
        segmentation_model: U-Net model for segmentation
        classification_model: Classification model (ResNet/Inception)
        device: Device to run inference on
        class_names: List of class names (defaults to Bethesda classes)
    """
    
    def __init__(self, segmentation_model, classification_model, 
                 device='cpu', class_names=None):
        self.segmentation_model = segmentation_model
        self.classification_model = classification_model
        self.device = device
        self.class_names = class_names or BETHESDA_CLASSES
        
        # Move models to device
        self.segmentation_model.to(device)
        self.classification_model.to(device)
        
        # Set to evaluation mode
        self.segmentation_model.eval()
        self.classification_model.eval()
    
    def segment_cells(self, image_tensor: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform cell/lesion segmentation.
        
        Args:
            image_tensor: Preprocessed image tensor
        
        Returns:
            tuple: (binary_mask, probability_map)
        """
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            
            # Get segmentation
            masks, probs = self.segmentation_model.predict(
                image_tensor,
                threshold=INFERENCE_CONFIG['segmentation_threshold']
            )
            
            # Convert to numpy
            mask = masks[0, 0].cpu().numpy()
            prob_map = probs[0, 0].cpu().numpy()
        
        return mask, prob_map
    
    def classify_cells(self, image_tensor: torch.Tensor) -> np.ndarray:
        """
        Classify cells according to Bethesda System.
        
        Args:
            image_tensor: Preprocessed image tensor
        
        Returns:
            numpy.ndarray: Classification probabilities
        """
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            
            # Get classification
            probs = self.classification_model.predict(image_tensor)
            probs = probs[0].cpu().numpy()
        
        return probs
    
    def analyze_image(self, image_path: str, 
                     perform_segmentation: bool = True) -> DiagnosisResult:
        """
        Complete analysis pipeline for a single image.
        
        Args:
            image_path: Path to the image file
            perform_segmentation: Whether to perform segmentation
        
        Returns:
            DiagnosisResult: Complete diagnosis results
        """
        # Preprocess image
        image_tensor = preprocess_for_model(image_path)
        
        # Segmentation (optional)
        segmentation_mask = None
        if perform_segmentation:
            segmentation_mask, _ = self.segment_cells(image_tensor)
        
        # Classification
        probabilities = self.classify_cells(image_tensor)
        
        # Get prediction
        predicted_idx = np.argmax(probabilities)
        predicted_class = self.class_names[predicted_idx]
        confidence = probabilities[predicted_idx]
        
        # Determine if biopsy is recommended
        biopsy_recommended = self._recommend_biopsy(predicted_class, confidence)
        
        # Determine if high risk
        high_risk = predicted_class in INFERENCE_CONFIG['high_risk_classes']
        
        # Create result
        result = DiagnosisResult(
            image_path=image_path,
            classification=predicted_class,
            confidence=float(confidence),
            all_probabilities=probabilities,
            segmentation_mask=segmentation_mask,
            biopsy_recommended=biopsy_recommended,
            high_risk=high_risk
        )
        
        return result
    
    def analyze_batch(self, image_paths: list, 
                     perform_segmentation: bool = True) -> list:
        """
        Analyze multiple images in batch.
        
        Args:
            image_paths: List of image paths
            perform_segmentation: Whether to perform segmentation
        
        Returns:
            list: List of DiagnosisResult objects
        """
        results = []
        for image_path in image_paths:
            result = self.analyze_image(image_path, perform_segmentation)
            results.append(result)
        
        return results
    
    def _recommend_biopsy(self, classification: str, confidence: float) -> bool:
        """
        Determine if biopsy should be recommended.
        
        Args:
            classification: Predicted class
            confidence: Prediction confidence
        
        Returns:
            bool: Whether biopsy is recommended
        """
        # Recommend biopsy for high-risk classifications
        if classification in INFERENCE_CONFIG['high_risk_classes']:
            # Also check confidence threshold
            if confidence >= INFERENCE_CONFIG['biopsy_threshold']:
                return True
        
        # Recommend biopsy for uncertain ASC-US or LSIL with high confidence
        if classification in ['ASC-US', 'LSIL']:
            if confidence >= 0.8:  # Higher threshold for borderline cases
                return True
        
        return False
    
    def get_attention_regions(self, image_tensor: torch.Tensor, 
                             top_k: int = 5) -> list:
        """
        Get regions of highest attention/probability.
        
        Args:
            image_tensor: Preprocessed image tensor
            top_k: Number of top regions to return
        
        Returns:
            list: List of region coordinates (x, y, confidence)
        """
        # Get segmentation probability map
        _, prob_map = self.segment_cells(image_tensor)
        
        # Find local maxima
        from scipy.ndimage import maximum_filter
        local_max = maximum_filter(prob_map, size=20)
        maxima_mask = (prob_map == local_max) & (prob_map > 0.5)
        
        # Get coordinates and probabilities
        y_coords, x_coords = np.where(maxima_mask)
        confidences = prob_map[maxima_mask]
        
        # Get top-k regions
        if len(confidences) > top_k:
            top_indices = np.argsort(confidences)[-top_k:]
            x_coords = x_coords[top_indices]
            y_coords = y_coords[top_indices]
            confidences = confidences[top_indices]
        
        regions = []
        for x, y, conf in zip(x_coords, y_coords, confidences):
            regions.append({
                'x': int(x),
                'y': int(y),
                'confidence': float(conf)
            })
        
        return regions


def create_inference_pipeline(segmentation_weights: Optional[str] = None,
                              classifier_weights: Optional[str] = None,
                              model_name: str = 'resnet50',
                              device: Optional[str] = None) -> InferencePipeline:
    """
    Factory function to create an inference pipeline.
    
    Args:
        segmentation_weights: Path to segmentation model weights
        classifier_weights: Path to classifier weights
        model_name: Name of classification model
        device: Device to use (auto-detect if None)
    
    Returns:
        InferencePipeline: Configured inference pipeline
    """
    from ..models import UNet, create_classifier, load_weights, get_device
    
    # Get device
    if device is None:
        device = get_device()
    else:
        device = torch.device(device)
    
    # Create models
    segmentation_model = UNet()
    classification_model = create_classifier(
        model_name=model_name,
        num_classes=len(BETHESDA_CLASSES)
    )
    
    # Load weights if provided
    if segmentation_weights:
        load_weights(segmentation_model, segmentation_weights, device)
    
    if classifier_weights:
        load_weights(classification_model, classifier_weights, device)
    
    # Create pipeline
    pipeline = InferencePipeline(
        segmentation_model=segmentation_model,
        classification_model=classification_model,
        device=device
    )
    
    return pipeline
