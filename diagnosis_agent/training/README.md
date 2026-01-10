# Training Instructions

This directory contains the training script for the Cervical Cancer Diagnosis Agent models.

## Supported Datasets

The training script supports the following public datasets:

1. **DCCL Dataset** (14,432 images)
   - Categories: Normal, LSIL, HSIL, Cancer
   - Source: DCCL Cervical Cancer Dataset

2. **SIPaKMeD Dataset** (996 images)
   - Pap smear cell classification dataset
   - 5 categories including normal and abnormal cells

3. **MobileODT Dataset**
   - Colposcopy images
   - Categories based on cervical lesion severity

## Dataset Structure

Organize your dataset in the following structure:

```
dataset_directory/
├── normal/
│   ├── image1.png
│   ├── image2.jpg
│   └── ...
├── lsil/
│   ├── image1.png
│   └── ...
├── hsil/
│   ├── image1.png
│   └── ...
└── cancer/
    ├── image1.png
    └── ...
```

## Training Commands

### Train Both Models (Classifier + Segmentation)

```bash
python training/train.py --dataset dccl --data_path /path/to/dccl/dataset
```

### Train Only Classifier

```bash
python training/train.py --dataset dccl --data_path /path/to/dccl/dataset --model classifier
```

### Train Only Segmentation Model

```bash
python training/train.py --dataset dccl --data_path /path/to/dccl/dataset --model segmentation
```

### Custom Training Parameters

```bash
python training/train.py \
  --dataset sipakmed \
  --data_path /path/to/sipakmed \
  --model both \
  --epochs 100 \
  --lr 0.0001 \
  --batch_size 32 \
  --device cuda
```

## Training Parameters

- `--dataset`: Dataset to use (`dccl`, `sipakmed`, `mobileodt`)
- `--data_path`: Path to dataset directory
- `--model`: Which model to train (`classifier`, `segmentation`, `both`)
- `--epochs`: Number of training epochs (default: 50)
- `--lr`: Learning rate (default: 0.0001)
- `--batch_size`: Batch size (default: 16)
- `--device`: Device to train on (`cuda` or `cpu`)

## Output

Trained model weights will be saved to:
```
diagnosis_agent/models/weights/
├── classifier.pth    # ResNet classifier weights
└── unet.pth         # U-Net segmentation weights
```

## Training Tips

1. **GPU Recommended**: Training on GPU significantly speeds up the process
2. **Batch Size**: Adjust based on your GPU memory (16-32 typical)
3. **Learning Rate**: Start with 1e-4, reduce if training is unstable
4. **Epochs**: 50-100 epochs typical for convergence
5. **Data Augmentation**: Enabled by default in config.py

## Monitoring Training

The training script displays:
- Training loss and accuracy (for classifier)
- Validation loss and accuracy
- Best model checkpoints

## After Training

Once training is complete, the models are ready for use:

```python
from diagnosis_agent import DiagnosisAgent

agent = DiagnosisAgent()
result = agent.analyze("test_image.png")
print(result)
```

## Troubleshooting

### Out of Memory Error
- Reduce batch size: `--batch_size 8`
- Use CPU: `--device cpu`

### Slow Training
- Enable GPU if available
- Reduce image size in config.py
- Use fewer workers in data loader

### Poor Performance
- Train for more epochs
- Ensure balanced dataset
- Check data preprocessing
- Adjust learning rate

## Requirements

All required packages are listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```
