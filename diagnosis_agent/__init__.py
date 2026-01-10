"""
Diagnosis Agent - AI Agent for Cervical Cancer Diagnosis Opinion

This package implements a multi-modal AI agent for cervical cancer diagnosis
based on medical image analysis using deep learning.

Main Components:
- DiagnosisAgent: Main agent class for diagnosis opinion
- Models: U-Net segmentation and ResNet/InceptionV3 classification
- Data: Dataset loaders and preprocessing utilities
- Inference: Inference pipeline and visualization
- Reports: Diagnosis report generation
- Training: Model training scripts

Example Usage:
    >>> from diagnosis_agent import DiagnosisAgent
    >>> 
    >>> # Initialize the agent
    >>> agent = DiagnosisAgent(
    ...     segmentation_weights="weights/unet_cervical.pth",
    ...     classifier_weights="weights/resnet50_bethesda.pth"
    ... )
    >>> 
    >>> # Analyze a Pap smear image
    >>> result = agent.analyze_image("patient_sample.png")
    >>> 
    >>> # Access results
    >>> print(f"Classification: {result.classification}")
    >>> print(f"Confidence: {result.confidence:.2%}")
    >>> print(f"Biopsy Recommended: {result.biopsy_recommended}")
    >>> 
    >>> # Generate report
    >>> agent.save_report(result, "diagnosis_report.pdf")
    >>> 
    >>> # Visualize results
    >>> agent.visualize_results(result, save_path="annotated_image.png")
"""

__version__ = "1.0.0"
__author__ = "Cervical Cancer Diagnosis Team"

from .agent import DiagnosisAgent
from .config import BETHESDA_CLASSES, MEDICAL_DISCLAIMER
from .inference import DiagnosisResult

# Expose main classes at package level
__all__ = [
    'DiagnosisAgent',
    'DiagnosisResult',
    'BETHESDA_CLASSES',
    'MEDICAL_DISCLAIMER',
]
