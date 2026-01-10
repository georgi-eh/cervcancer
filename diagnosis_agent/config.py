"""
Configuration settings for the Diagnosis Agent.
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
WEIGHTS_DIR = BASE_DIR / "weights"
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Bethesda System classifications
BETHESDA_CLASSES = [
    "NILM",      # Normal/Negative for Intraepithelial Lesion or Malignancy
    "ASC-US",    # Atypical Squamous Cells of Undetermined Significance
    "LSIL",      # Low-grade Squamous Intraepithelial Lesion
    "ASC-H",     # Atypical Squamous Cells, cannot exclude HSIL
    "HSIL",      # High-grade Squamous Intraepithelial Lesion
    "AGC",       # Atypical Glandular Cells
    "AIS",       # Adenocarcinoma in situ
    "SCC",       # Squamous Cell Carcinoma
]

# Model configurations
UNET_CONFIG = {
    "in_channels": 3,
    "out_channels": 1,
    "features": [64, 128, 256, 512],
    "dropout": 0.1,
}

RESNET_CONFIG = {
    "model_name": "resnet50",
    "num_classes": len(BETHESDA_CLASSES),
    "pretrained": True,
}

INCEPTION_CONFIG = {
    "model_name": "inception_v3",
    "num_classes": len(BETHESDA_CLASSES),
    "pretrained": True,
    "aux_logits": False,
}

# Image preprocessing
IMAGE_CONFIG = {
    "input_size": (224, 224),
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}

# Training configurations
TRAINING_CONFIG = {
    "batch_size": 32,
    "num_epochs": 100,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "patience": 10,
}

# Inference thresholds
INFERENCE_CONFIG = {
    "confidence_threshold": 0.7,
    "segmentation_threshold": 0.5,
    "biopsy_threshold": 0.6,  # Confidence threshold for biopsy recommendation
    "high_risk_classes": ["ASC-H", "HSIL", "AGC", "AIS", "SCC"],
}

# Dataset paths (to be configured by user)
DATASET_PATHS = {
    "DCCL": DATA_DIR / "dccl",
    "SIPaKMeD": DATA_DIR / "sipakmed",
    "MobileODT": DATA_DIR / "mobileodt",
    "TCGA_CESC": DATA_DIR / "tcga_cesc",
}

# Medical disclaimer
MEDICAL_DISCLAIMER = """
IMPORTANT MEDICAL DISCLAIMER:
This is a decision support tool intended to assist healthcare professionals.
It is NOT a standalone diagnostic device and should not be used as the sole
basis for clinical decisions. All results must be reviewed and interpreted by
qualified medical professionals. Final diagnostic decisions should be made by
licensed physicians based on comprehensive clinical evaluation.
"""
