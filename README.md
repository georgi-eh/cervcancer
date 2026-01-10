# Cervical Cancer Diagnosis Agent

A medical AI agent for analyzing cervical cancer images (Pap smear, colposcopy) and providing risk assessment with visual identification of suspicious regions.

## Features

- **Risk Score (0-100)**: Single percentage indicating cancer/precancer risk
- **Visual Identification**: Highlighted regions showing where risk is located
- **Color-Coded Overlays**: 
  - Green: Normal/healthy tissue
  - Yellow: Moderate risk areas
  - Orange/Red: High risk suspicious areas
- **Clinical Recommendations**: Evidence-based recommendations for follow-up

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Basic Usage

```python
from diagnosis_agent import DiagnosisAgent

# Initialize the agent
agent = DiagnosisAgent()

# Analyze an image
result = agent.analyze("patient_image.png")

# View results
print(result)  # Displays formatted risk assessment

print(result.risk_score)        # e.g., 73
print(result.risk_category)     # e.g., "High Risk"
print(result.recommendation)    # e.g., "Colposcopy and biopsy recommended"

# Save annotated image with risk regions highlighted
result.save_annotated_image("result_with_overlay.png")
```

### Example Output

```
═══════════════════════════════════════════
  CERVICAL CANCER RISK ASSESSMENT
═══════════════════════════════════════════
  Risk Score:      73/100
  Risk Category:   HIGH RISK
  
  Recommendation:  Colposcopy and biopsy 
                   recommended
                   
  ⚠️  This is a decision support tool.
      Final diagnosis must be made by
      a qualified physician.
═══════════════════════════════════════════
```

## Risk Categories

| Risk Score | Category | Meaning | Recommendation |
|------------|----------|---------|----------------|
| 0-20 | Low Risk | Likely normal | Routine screening |
| 21-50 | Moderate Risk | Needs follow-up | Follow-up examination |
| 51-80 | High Risk | Likely precancerous (HSIL) | Colposcopy and biopsy |
| 81-100 | Very High Risk | Likely cancerous | Immediate biopsy |

## Architecture

```
Input Image → Preprocessing → U-Net Segmentation → Risk Region Detection
                                    ↓
                           ResNet Classifier → Risk Score (0-100)
                                    ↓
                           Overlay Generation → Annotated Image
```

### Components

1. **Image Preprocessing**: Normalization, resizing, enhancement
2. **U-Net Segmentation**: Identifies suspicious regions
3. **ResNet Classifier**: Calculates risk score (0-100)
4. **Visualization**: Creates annotated images with heatmaps and bounding boxes

## Project Structure

```
diagnosis_agent/
├── __init__.py
├── agent.py                 # Main DiagnosisAgent class
├── config.py                # Configuration settings
├── models/
│   ├── __init__.py
│   ├── unet.py             # U-Net segmentation model
│   ├── classifier.py       # ResNet classifier
│   └── weights/            # Model weights (empty until trained)
├── data/
│   ├── __init__.py
│   ├── datasets.py         # Dataset loaders
│   └── preprocessing.py    # Image preprocessing
├── visualization/
│   ├── __init__.py
│   └── overlay.py          # Heatmap and annotation generation
├── training/
│   ├── train.py            # Training script
│   └── README.md           # Training instructions
└── examples/
    └── demo.py             # Usage examples
```

## Training

The agent supports training on public cervical cancer datasets:

- **DCCL Dataset** (14,432 images)
- **SIPaKMeD Dataset** (996 images)
- **MobileODT Dataset**

### Train Models

```bash
# Train both classifier and segmentation models
python diagnosis_agent/training/train.py --dataset dccl --data_path /path/to/dccl

# Train only classifier
python diagnosis_agent/training/train.py --dataset dccl --data_path /path/to/dccl --model classifier

# Custom training parameters
python diagnosis_agent/training/train.py \
  --dataset sipakmed \
  --data_path /path/to/sipakmed \
  --epochs 100 \
  --lr 0.0001 \
  --batch_size 32
```

See [training/README.md](diagnosis_agent/training/README.md) for detailed training instructions.

## Advanced Usage

### Batch Analysis

```python
from diagnosis_agent import DiagnosisAgent

agent = DiagnosisAgent()

# Analyze multiple images
image_paths = ["image1.png", "image2.jpg", "image3.tiff"]
results = agent.batch_analyze(image_paths, output_dir="results")

for result in results:
    print(f"Risk Score: {result.risk_score}/100")
    print(f"Category: {result.risk_category}")
```

### Custom Visualization

```python
# Analyze without heatmap overlay
result = agent.analyze("image.png", show_heatmap=False)

# Analyze with only contours (no heatmap)
result = agent.analyze("image.png", show_heatmap=False, show_contours=True)
```

### Access Detailed Information

```python
result = agent.analyze("image.png")

# Class probabilities
print(result.probabilities)  # [Normal, LSIL, HSIL, Cancer]

# Risk breakdown
print(f"Normal: {result.probabilities[0]:.2%}")
print(f"LSIL: {result.probabilities[1]:.2%}")
print(f"HSIL: {result.probabilities[2]:.2%}")
print(f"Cancer: {result.probabilities[3]:.2%}")
```

## Supported Image Formats

- PNG (`.png`)
- JPEG (`.jpg`, `.jpeg`)
- TIFF (`.tiff`, `.tif`)

## Requirements

- Python 3.8+
- PyTorch 2.0+
- OpenCV
- NumPy
- Pillow
- scikit-learn
- matplotlib
- albumentations

See [requirements.txt](requirements.txt) for complete list.

## Web UI

A simple web interface is available for easy image upload and analysis.

### Run Locally

```bash
# Install web dependencies (includes PyTorch for real model inference)
pip install -r requirements-web.txt

# OR install minimal dependencies for demo mode only
pip install -r requirements-demo.txt

# Run the Streamlit app
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Features

- **Drag & drop image upload** - Easy file selection for PNG/JPG images
- **Real-time analysis** - Instant risk assessment with visual feedback
- **Side-by-side comparison** - Original vs annotated images
- **Color-coded risk levels** - Clear visual indicators (green → red)
- **Clinical recommendations** - Evidence-based next steps
- **Download results** - Save annotated images

### Deploy to Render

1. Fork this repository
2. Sign up at [Render](https://render.com)
3. Create a new Web Service
4. Connect your GitHub repository
5. Render will automatically detect `render.yaml` and deploy

Alternative deployment using the Render dashboard:
- **Build Command**: `pip install -r requirements-web.txt` (or `requirements-demo.txt` for demo-only)
- **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

**Note**: For faster deployment with smaller build size, use `requirements-demo.txt` which only supports demo mode without model inference.

### Deploy to Heroku

```bash
# Login to Heroku
heroku login

# Create new app
heroku create your-app-name

# Deploy
git push heroku main
```

The `Procfile` and `runtime.txt` are already configured for Heroku deployment.

### Demo Mode

The web UI includes a **demo mode** that works without trained model weights:
- Generates simulated risk scores
- Creates example heatmap overlays
- Demonstrates the complete user interface

This allows you to preview the system before training models or deploying with real weights.

## Demo

Run the demo script to see example usage:

```bash
python diagnosis_agent/examples/demo.py
```

## Configuration

Modify `diagnosis_agent/config.py` to customize:

- Model input size
- Risk thresholds
- Color coding
- Visualization settings
- Training parameters

## Important Notes

⚠️ **Medical Disclaimer**: This is a decision support tool for research and educational purposes. Final diagnosis must be made by qualified medical professionals.

## License

This project is for research and educational purposes.

## Contributing

Contributions are welcome! Please ensure code quality and add tests for new features.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{cervical_cancer_diagnosis_agent,
  title={Cervical Cancer Diagnosis Agent},
  author={Your Name},
  year={2024},
  url={https://github.com/georgi-eh/cervcancer}
}
```

## Contact

For questions or issues, please open an issue on GitHub.
