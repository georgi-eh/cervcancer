# Model Weights Directory

This directory will contain trained model weights after training.

## Expected Files

After training, you should have:

- `classifier.pth` - ResNet classifier weights
- `unet.pth` - U-Net segmentation weights

## Training

To train the models and generate weights, run:

```bash
python ../training/train.py --dataset dccl --data_path /path/to/data
```

See `../training/README.md` for detailed training instructions.

## Pre-trained Weights

If you have pre-trained weights, place them in this directory:

```
weights/
├── classifier.pth
└── unet.pth
```

The DiagnosisAgent will automatically load these weights when initialized.
