# Multi-AI-agent System for Cervical Cancer Diagnosis

## Overview

This repository implements an AI-powered **Diagnosis Opinion Agent** for cervical cancer diagnosis. The agent analyzes medical images (Pap smear cytology, colposcopy, histopathology) to provide diagnostic opinions based on the **Bethesda System** classification.

## Features

- **Deep Learning Models**
  - U-Net architecture for cell/lesion segmentation
  - ResNet-50 and InceptionV3 for Bethesda System classification
  - Pre-trained models with transfer learning support

- **Bethesda System Classification**
  - NILM (Normal/Negative for Intraepithelial Lesion or Malignancy)
  - ASC-US (Atypical Squamous Cells of Undetermined Significance)
  - LSIL (Low-grade Squamous Intraepithelial Lesion)
  - ASC-H (Atypical Squamous Cells, cannot exclude HSIL)
  - HSIL (High-grade Squamous Intraepithelial Lesion)
  - AGC (Atypical Glandular Cells)
  - AIS (Adenocarcinoma in situ)
  - SCC (Squamous Cell Carcinoma)

- **Comprehensive Analysis**
  - Image segmentation with region highlighting
  - Multi-class classification with confidence scores
  - Biopsy recommendation system
  - Structured PDF/text report generation
  - Result visualization with heatmaps

- **Dataset Support**
  - DCCL (Deep Cervical Cytology Lesions) - 14,432 images
  - SIPaKMeD - 996 images, 5 categories
  - MobileODT - Colposcopy images
  - TCGA-CESC - Histopathology slides

## Installation

1. **Clone the repository**
```bash
git clone https://github.com/georgi-eh/cervcancer.git
cd cervcancer
```

2. **Install dependencies**
```bash
pip install -r diagnosis_agent/requirements.txt
```

## Quick Start

```python
from diagnosis_agent import DiagnosisAgent

# Initialize the agent
agent = DiagnosisAgent(
    segmentation_weights="weights/unet_cervical.pth",
    classifier_weights="weights/resnet50_bethesda.pth"
)

# Analyze a Pap smear image
result = agent.analyze_image("patient_sample.png")

# Access results
print(f"Classification: {result.classification}")  # e.g., "HSIL"
print(f"Confidence: {result.confidence:.2%}")       # e.g., "87.5%"
print(f"Biopsy Recommended: {result.biopsy_recommended}")

# Generate structured report
agent.save_report(result, "diagnosis_report.pdf")

# Visualize segmented regions
agent.visualize_results(result, save_path="annotated_image.png")
```

## Project Structure

```
diagnosis_agent/
├── __init__.py              # Package initialization
├── agent.py                 # Main DiagnosisAgent class
├── config.py                # Configuration settings
├── requirements.txt         # Dependencies
├── models/
│   ├── __init__.py
│   ├── unet.py             # U-Net segmentation model
│   ├── classifier.py       # ResNet/Inception classifier
│   └── utils.py            # Model utilities
├── data/
│   ├── __init__.py
│   ├── datasets.py         # Dataset loaders (DCCL, SIPaKMeD, etc.)
│   ├── transforms.py       # Image augmentations
│   └── preprocessing.py    # Image preprocessing
├── inference/
│   ├── __init__.py
│   ├── pipeline.py         # Inference pipeline
│   └── visualization.py    # Result visualization
├── reports/
│   ├── __init__.py
│   └── generator.py        # Diagnosis report generation
└── training/
    ├── __init__.py
    ├── train_segmentation.py
    └── train_classifier.py
```

## Usage Examples

### Basic Image Analysis

```python
from diagnosis_agent import DiagnosisAgent

agent = DiagnosisAgent()
result = agent.analyze_image("sample.png")
print(result.classification, result.confidence)
```

### Batch Processing

```python
image_paths = ["sample1.png", "sample2.png", "sample3.png"]
results = agent.batch_analyze(image_paths)

for result in results:
    print(f"{result.image_path}: {result.classification}")
```

### Generate Reports

```python
patient_info = {
    'Patient ID': 'P12345',
    'Name': 'Jane Doe',
    'Age': '45'
}

agent.save_report(
    result,
    save_path="diagnosis_report.pdf",
    patient_info=patient_info
)
```

## Training Models

### Train Segmentation Model

```bash
cd diagnosis_agent/training
python train_segmentation.py \
    --train-images path/to/train/images \
    --train-masks path/to/train/masks \
    --val-images path/to/val/images \
    --val-masks path/to/val/masks \
    --epochs 100 \
    --batch-size 32
```

### Train Classification Model

```bash
python train_classifier.py \
    --dataset DCCL \
    --data-root path/to/dccl \
    --model resnet50 \
    --epochs 100 \
    --batch-size 32
```

## Medical Disclaimer

⚠️ **IMPORTANT MEDICAL DISCLAIMER**

This is a **decision support tool** intended to assist healthcare professionals. It is **NOT** a standalone diagnostic device and should not be used as the sole basis for clinical decisions. All results must be reviewed and interpreted by qualified medical professionals. Final diagnostic decisions should be made by licensed physicians based on comprehensive clinical evaluation.

## Dependencies

- PyTorch >= 2.0.0
- torchvision >= 0.15.0
- OpenCV >= 4.8.0
- Pillow >= 10.0.0
- NumPy >= 1.24.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0
- fpdf2 >= 2.7.0

See `diagnosis_agent/requirements.txt` for complete list.

## License

This project is for research and educational purposes.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions or issues, please open an issue on GitHub.
