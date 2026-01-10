"""
Main DiagnosisAgent class - AI Agent for Diagnosis Opinion.
"""
import os
from pathlib import Path
from typing import Optional, Union, List
import numpy as np
from PIL import Image

from .config import BETHESDA_CLASSES, MEDICAL_DISCLAIMER, INFERENCE_CONFIG
from .models import get_device
from .inference import create_inference_pipeline, DiagnosisResult, visualize_diagnosis_results, save_visualization
from .reports import generate_report
from .data import load_image


class DiagnosisAgent:
    """
    AI Agent for Cervical Cancer Diagnosis Opinion.
    
    This agent analyzes medical images (Pap smear, colposcopy, histopathology)
    to provide diagnostic opinions based on the Bethesda System classification.
    
    Args:
        segmentation_weights: Path to U-Net segmentation model weights
        classifier_weights: Path to classification model weights
        model_name: Classification model architecture ('resnet50' or 'inception_v3')
        device: Device to run inference on (auto-detect if None)
    
    Example:
        >>> agent = DiagnosisAgent(
        ...     segmentation_weights="weights/unet_cervical.pth",
        ...     classifier_weights="weights/resnet50_bethesda.pth"
        ... )
        >>> result = agent.analyze_image("patient_sample.png")
        >>> print(f"Classification: {result.classification}")
        >>> print(f"Confidence: {result.confidence:.2%}")
    """
    
    def __init__(
        self,
        segmentation_weights: Optional[str] = None,
        classifier_weights: Optional[str] = None,
        model_name: str = 'resnet50',
        device: Optional[str] = None
    ):
        # Store configuration
        self.model_name = model_name
        self.class_names = BETHESDA_CLASSES
        
        # Setup device
        if device is None:
            self.device = get_device()
        else:
            import torch
            self.device = torch.device(device)
        
        # Create inference pipeline
        self.pipeline = create_inference_pipeline(
            segmentation_weights=segmentation_weights,
            classifier_weights=classifier_weights,
            model_name=model_name,
            device=self.device
        )
        
        print(f"DiagnosisAgent initialized successfully")
        print(f"Device: {self.device}")
        print(f"Classification model: {model_name}")
        print(MEDICAL_DISCLAIMER)
    
    def analyze_image(
        self,
        image_path: Union[str, Path],
        perform_segmentation: bool = True
    ) -> DiagnosisResult:
        """
        Main analysis entry point - analyzes a single medical image.
        
        Args:
            image_path: Path to the image file
            perform_segmentation: Whether to perform cell/lesion segmentation
        
        Returns:
            DiagnosisResult: Complete diagnosis results including classification,
                           confidence, segmentation mask, and recommendations
        
        Example:
            >>> result = agent.analyze_image("pap_smear.png")
            >>> print(result.classification)  # "HSIL"
            >>> print(result.confidence)      # 0.875
        """
        return self.pipeline.analyze_image(
            image_path=str(image_path),
            perform_segmentation=perform_segmentation
        )
    
    def segment_cells(self, image: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """
        Perform cell/lesion segmentation on an image.
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
        
        Returns:
            numpy.ndarray: Binary segmentation mask
        
        Example:
            >>> mask = agent.segment_cells("sample.png")
            >>> print(mask.shape)  # (height, width)
        """
        from .data import preprocess_for_model
        
        # Preprocess image
        image_tensor = preprocess_for_model(image)
        
        # Get segmentation
        mask, _ = self.pipeline.segment_cells(image_tensor)
        
        return mask
    
    def classify_cells(self, image: Union[str, Path, np.ndarray, Image.Image]) -> dict:
        """
        Classify cells according to the Bethesda System.
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
        
        Returns:
            dict: Classification results with class names and probabilities
        
        Example:
            >>> result = agent.classify_cells("sample.png")
            >>> print(result['classification'])  # "HSIL"
            >>> print(result['confidence'])      # 0.875
            >>> print(result['all_probabilities'])  # {'NILM': 0.02, 'ASC-US': 0.03, ...}
        """
        from .data import preprocess_for_model
        
        # Preprocess image
        image_tensor = preprocess_for_model(image)
        
        # Get classification
        probabilities = self.pipeline.classify_cells(image_tensor)
        
        # Format results
        predicted_idx = np.argmax(probabilities)
        
        result = {
            'classification': self.class_names[predicted_idx],
            'confidence': float(probabilities[predicted_idx]),
            'all_probabilities': {
                class_name: float(prob)
                for class_name, prob in zip(self.class_names, probabilities)
            }
        }
        
        return result
    
    def generate_report(
        self,
        analysis_results: DiagnosisResult,
        patient_info: Optional[dict] = None,
        physician_info: Optional[dict] = None,
        output_format: str = 'text'
    ) -> str:
        """
        Generate a structured diagnosis report.
        
        Args:
            analysis_results: DiagnosisResult from analyze_image()
            patient_info: Optional patient information dictionary
            physician_info: Optional physician information dictionary
            output_format: Report format ('text' or 'pdf')
        
        Returns:
            str: Report content (text) or path to saved file (pdf)
        
        Example:
            >>> result = agent.analyze_image("sample.png")
            >>> report = agent.generate_report(result)
            >>> print(report)
        """
        report = generate_report(
            analysis_results,
            patient_info=patient_info,
            physician_info=physician_info
        )
        
        if output_format == 'text':
            return report.generate_text_report()
        else:
            raise ValueError(f"Unsupported format: {output_format}. Use 'text'.")
    
    def save_report(
        self,
        analysis_results: DiagnosisResult,
        save_path: Union[str, Path],
        patient_info: Optional[dict] = None,
        physician_info: Optional[dict] = None
    ):
        """
        Generate and save a diagnosis report to file.
        
        Args:
            analysis_results: DiagnosisResult from analyze_image()
            save_path: Path to save the report
            patient_info: Optional patient information dictionary
            physician_info: Optional physician information dictionary
        
        Example:
            >>> result = agent.analyze_image("sample.png")
            >>> agent.save_report(result, "diagnosis_report.pdf")
        """
        report = generate_report(
            analysis_results,
            patient_info=patient_info,
            physician_info=physician_info
        )
        
        save_path = Path(save_path)
        
        if save_path.suffix == '.pdf':
            report.save_pdf(str(save_path))
        elif save_path.suffix == '.txt':
            report.save_text(str(save_path))
        else:
            raise ValueError(f"Unsupported file format: {save_path.suffix}. Use .pdf or .txt")
    
    def get_biopsy_recommendation(
        self,
        classification: str,
        confidence: float
    ) -> dict:
        """
        Get biopsy recommendation based on classification and confidence.
        
        Args:
            classification: Predicted class (Bethesda System)
            confidence: Prediction confidence (0-1)
        
        Returns:
            dict: Biopsy recommendation with reasoning
        
        Example:
            >>> rec = agent.get_biopsy_recommendation("HSIL", 0.875)
            >>> print(rec['recommended'])  # True
            >>> print(rec['reason'])
        """
        recommended = self.pipeline._recommend_biopsy(classification, confidence)
        
        # Generate reasoning
        if recommended:
            if classification in INFERENCE_CONFIG['high_risk_classes']:
                reason = (
                    f"{classification} is a high-risk classification. "
                    f"Biopsy is recommended for further investigation "
                    f"(confidence: {confidence*100:.1f}%)."
                )
            else:
                reason = (
                    f"Borderline classification ({classification}) with high confidence "
                    f"({confidence*100:.1f}%). Biopsy recommended for confirmation."
                )
        else:
            reason = (
                f"Classification ({classification}) with confidence {confidence*100:.1f}% "
                f"does not warrant immediate biopsy. Standard follow-up recommended."
            )
        
        return {
            'recommended': recommended,
            'classification': classification,
            'confidence': confidence,
            'reason': reason
        }
    
    def visualize_results(
        self,
        analysis_results: DiagnosisResult,
        save_path: Optional[Union[str, Path]] = None
    ):
        """
        Visualize analysis results with segmentation and classification.
        
        Args:
            analysis_results: DiagnosisResult from analyze_image()
            save_path: Optional path to save visualization
        
        Returns:
            matplotlib.figure.Figure: Visualization figure
        
        Example:
            >>> result = agent.analyze_image("sample.png")
            >>> agent.visualize_results(result, save_path="annotated_image.png")
        """
        # Load original image
        image = load_image(analysis_results.image_path)
        
        # Create visualization
        fig = visualize_diagnosis_results(
            image=image,
            segmentation_mask=analysis_results.segmentation_mask or np.zeros_like(image[:, :, 0]),
            classification_probs=analysis_results.all_probabilities,
            class_names=self.class_names,
            biopsy_recommended=analysis_results.biopsy_recommended
        )
        
        # Save if requested
        if save_path:
            save_visualization(fig, str(save_path))
        
        return fig
    
    def batch_analyze(
        self,
        image_paths: List[Union[str, Path]],
        perform_segmentation: bool = True
    ) -> List[DiagnosisResult]:
        """
        Analyze multiple images in batch.
        
        Args:
            image_paths: List of image file paths
            perform_segmentation: Whether to perform segmentation
        
        Returns:
            list: List of DiagnosisResult objects
        
        Example:
            >>> images = ["sample1.png", "sample2.png", "sample3.png"]
            >>> results = agent.batch_analyze(images)
            >>> for result in results:
            ...     print(f"{result.image_path}: {result.classification}")
        """
        return self.pipeline.analyze_batch(
            image_paths=[str(p) for p in image_paths],
            perform_segmentation=perform_segmentation
        )
