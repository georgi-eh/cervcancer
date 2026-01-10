"""
Configuration file for the Cervical Cancer Diagnosis Agent
"""

import os

# Model Configuration
MODEL_INPUT_SIZE = (256, 256)  # Input image size for models
NUM_CLASSES = 4  # Normal, LSIL, HSIL, Cancer
SEGMENTATION_CLASSES = 2  # Background, Suspicious region

# Risk Score Thresholds
RISK_THRESHOLDS = {
    'low': (0, 20),
    'moderate': (21, 50),
    'high': (51, 80),
    'very_high': (81, 100)
}

# Risk Categories
RISK_CATEGORIES = {
    'low': 'Low Risk',
    'moderate': 'Moderate Risk',
    'high': 'High Risk',
    'very_high': 'Very High Risk'
}

# Recommendations
RECOMMENDATIONS = {
    'low': 'Routine screening as per guidelines',
    'moderate': 'Follow-up examination recommended',
    'high': 'Colposcopy and biopsy recommended',
    'very_high': 'Immediate colposcopy and biopsy recommended'
}

# Risk Weights for Classes (Normal, LSIL, HSIL, Cancer)
RISK_WEIGHTS = [0.0, 30.0, 70.0, 100.0]

# Visualization Configuration
OVERLAY_ALPHA = 0.4  # Transparency for heatmap overlay
COLORMAP = 'jet'  # Colormap for heatmap (jet, hot, etc.)

# Color coding for risk regions (RGB)
COLORS = {
    'low': (0, 255, 0),      # Green
    'moderate': (255, 255, 0),  # Yellow
    'high': (255, 165, 0),    # Orange
    'very_high': (255, 0, 0)  # Red
}

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, 'models', 'weights')
CLASSIFIER_WEIGHTS = os.path.join(WEIGHTS_DIR, 'classifier.pth')
SEGMENTATION_WEIGHTS = os.path.join(WEIGHTS_DIR, 'unet.pth')

# Training Configuration
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1

# Data Augmentation
USE_AUGMENTATION = True
AUGMENTATION_CONFIG = {
    'rotation_range': 20,
    'width_shift_range': 0.1,
    'height_shift_range': 0.1,
    'horizontal_flip': True,
    'vertical_flip': True,
    'zoom_range': 0.1
}

# Device Configuration
DEVICE = 'cuda'  # Will fallback to 'cpu' if CUDA not available

# Training Configuration (extended)
TRAINING_CONFIG = {
    'batch_size': 16,
    'learning_rate': 1e-4,
    'num_epochs': 50,
    'patience': 10,  # Early stopping patience
    'weight_decay': 1e-5,
    'scheduler_factor': 0.5,
    'scheduler_patience': 5
}

# Bethesda classification classes
BETHESDA_CLASSES = ['NILM', 'ASC-US', 'LSIL', 'ASC-H', 'HSIL', 'AGC', 'AIS', 'SCC']
