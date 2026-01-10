"""
Main Cervical Cancer Diagnosis Agent
"""

import os
import torch
import numpy as np
from PIL import Image

from .config import (
    CLASSIFIER_WEIGHTS, SEGMENTATION_WEIGHTS, DEVICE,
    RISK_THRESHOLDS, RISK_CATEGORIES, RECOMMENDATIONS,
    MODEL_INPUT_SIZE
)
from .data.preprocessing import ImagePreprocessor
from .models.classifier import get_classifier
from .models.unet import get_unet
from .visualization.overlay import (
    create_annotated_image, add_risk_info_to_image, save_visualization
)


class DiagnosisResult:
    """Container for diagnosis results"""
    
    def __init__(self, risk_score, risk_category, recommendation, 
                 annotated_image, probabilities=None):
        """
        Args:
            risk_score: Risk score (0-100)
            risk_category: Risk category string
            recommendation: Recommendation string
            annotated_image: Annotated image (numpy array)
            probabilities: Class probabilities (optional)
        """
        self.risk_score = risk_score
        self.risk_category = risk_category
        self.recommendation = recommendation
        self.annotated_image = annotated_image
        self.probabilities = probabilities
    
    def save_annotated_image(self, output_path):
        """
        Save annotated image to file
        
        Args:
            output_path: Path to save image
        """
        save_visualization(self.annotated_image, output_path)
        print(f"Annotated image saved to: {output_path}")
    
    def __str__(self):
        """String representation of diagnosis result"""
        return f"""
═══════════════════════════════════════════
  CERVICAL CANCER RISK ASSESSMENT
═══════════════════════════════════════════
  Risk Score:      {int(self.risk_score)}/100
  Risk Category:   {self.risk_category.upper()}
  
  Recommendation:  {self.recommendation}
                   
  ⚠️  This is a decision support tool.
      Final diagnosis must be made by
      a qualified physician.
═══════════════════════════════════════════
"""


class DiagnosisAgent:
    """
    Cervical Cancer Diagnosis Agent
    
    Analyzes medical images and provides:
    1. Risk score (0-100)
    2. Annotated image with highlighted risk regions
    3. Clinical recommendation
    """
    
    def __init__(self, classifier_weights=None, segmentation_weights=None, 
                 device=None):
        """
        Initialize the diagnosis agent
        
        Args:
            classifier_weights: Path to classifier weights (optional)
            segmentation_weights: Path to segmentation weights (optional)
            device: Device to run models on ('cuda' or 'cpu')
        """
        # Set device
        if device is None:
            self.device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Initializing Diagnosis Agent on device: {self.device}")
        
        # Initialize preprocessor
        self.preprocessor = ImagePreprocessor()
        
        # Load models
        classifier_path = classifier_weights or CLASSIFIER_WEIGHTS
        segmentation_path = segmentation_weights or SEGMENTATION_WEIGHTS
        
        # Initialize classifier
        self.classifier = get_classifier(pretrained_path=classifier_path)
        self.classifier.to(self.device)
        self.classifier.eval()
        
        # Initialize segmentation model
        self.segmentation_model = get_unet(pretrained_path=segmentation_path)
        self.segmentation_model.to(self.device)
        self.segmentation_model.eval()
        
        print("Diagnosis Agent initialized successfully")
    
    def _get_risk_category(self, risk_score):
        """
        Get risk category from risk score
        
        Args:
            risk_score: Risk score (0-100)
            
        Returns:
            str: Risk category
        """
        for category, (low, high) in RISK_THRESHOLDS.items():
            if low <= risk_score <= high:
                return RISK_CATEGORIES[category]
        return RISK_CATEGORIES['very_high']
    
    def _get_recommendation(self, risk_score):
        """
        Get recommendation from risk score
        
        Args:
            risk_score: Risk score (0-100)
            
        Returns:
            str: Recommendation
        """
        for category, (low, high) in RISK_THRESHOLDS.items():
            if low <= risk_score <= high:
                return RECOMMENDATIONS[category]
        return RECOMMENDATIONS['very_high']
    
    def analyze(self, image_path, show_contours=True, show_heatmap=True):
        """
        Analyze cervical cancer image
        
        Args:
            image_path: Path to image file (PNG, JPG, TIFF)
            show_contours: Whether to show contours on annotated image
            show_heatmap: Whether to show heatmap overlay
            
        Returns:
            DiagnosisResult: Diagnosis results
        """
        print(f"Analyzing image: {image_path}")
        
        # Load and preprocess image
        image_tensor, original_image = self.preprocessor.preprocess_from_path(image_path)
        image_tensor = image_tensor.to(self.device)
        
        # Get risk score from classifier
        with torch.no_grad():
            risk_score = self.classifier.predict_risk_score(image_tensor)
            risk_score = risk_score.item()
            
            # Get class probabilities
            probabilities = self.classifier.predict_proba(image_tensor)
            probabilities = probabilities.cpu().numpy()[0]
        
        # Get segmentation mask
        with torch.no_grad():
            seg_output = self.segmentation_model(image_tensor)
            seg_mask = torch.sigmoid(seg_output).cpu().numpy()[0, 0]
        
        # Get risk category and recommendation
        risk_category = self._get_risk_category(risk_score)
        recommendation = self._get_recommendation(risk_score)
        
        # Create annotated image
        original_array = np.array(original_image)
        annotated_image = create_annotated_image(
            original_array, seg_mask, risk_score,
            show_contours=show_contours,
            show_heatmap=show_heatmap
        )
        
        # Add risk info to image
        annotated_image = add_risk_info_to_image(
            annotated_image, risk_score, risk_category, recommendation
        )
        
        # Create result object
        result = DiagnosisResult(
            risk_score=risk_score,
            risk_category=risk_category,
            recommendation=recommendation,
            annotated_image=annotated_image,
            probabilities=probabilities
        )
        
        print(f"Analysis complete - Risk Score: {int(risk_score)}/100")
        
        return result
    
    def batch_analyze(self, image_paths, output_dir=None):
        """
        Analyze multiple images
        
        Args:
            image_paths: List of image paths
            output_dir: Directory to save annotated images (optional)
            
        Returns:
            list: List of DiagnosisResult objects
        """
        results = []
        
        for i, image_path in enumerate(image_paths):
            print(f"\n[{i+1}/{len(image_paths)}] Processing: {image_path}")
            
            try:
                result = self.analyze(image_path)
                results.append(result)
                
                # Save annotated image if output_dir provided
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                    basename = os.path.basename(image_path)
                    name, ext = os.path.splitext(basename)
                    output_path = os.path.join(output_dir, f"{name}_annotated{ext}")
                    result.save_annotated_image(output_path)
                    
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results.append(None)
        
        print(f"\n✓ Batch analysis complete: {len(results)} images processed")
        
        return results
