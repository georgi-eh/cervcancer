"""
Training script for classification model (ResNet/InceptionV3).
"""
import os
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

from ..models import create_classifier, save_checkpoint, get_device
from ..data import get_training_transforms, get_validation_transforms
from ..config import TRAINING_CONFIG, BETHESDA_CLASSES


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc="Training")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        
        # Handle InceptionV3 auxiliary outputs
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Metrics
        total_loss += loss.item()
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    
    return avg_loss, accuracy


def validate_epoch(model, dataloader, criterion, device, class_names=None):
    """Validate for one epoch."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validation")
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            
            # Handle InceptionV3 auxiliary outputs
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            loss = criterion(outputs, labels)
            
            # Metrics
            total_loss += loss.item()
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    # Print classification report
    if class_names:
        print("\nClassification Report:")
        print(classification_report(
            all_labels, 
            all_preds, 
            target_names=class_names,
            zero_division=0
        ))
    
    return avg_loss, accuracy, f1


def train_classifier_model(
    train_dataset,
    val_dataset,
    model_name='resnet50',
    num_classes=8,
    num_epochs=100,
    batch_size=32,
    learning_rate=1e-4,
    weight_decay=1e-5,
    save_dir='checkpoints',
    device=None,
    class_names=None
):
    """
    Train classification model.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        model_name: Model architecture ('resnet50' or 'inception_v3')
        num_classes: Number of output classes
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        weight_decay: Weight decay for optimizer
        save_dir: Directory to save checkpoints
        device: Device to train on
        class_names: List of class names for reporting
    
    Returns:
        nn.Module: Trained model
    """
    # Setup
    if device is None:
        device = get_device()
    
    if class_names is None:
        class_names = BETHESDA_CLASSES
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Create model
    model = create_classifier(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=True
    )
    model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )
    
    # Training loop
    best_val_loss = float('inf')
    best_accuracy = 0.0
    patience_counter = 0
    patience = TRAINING_CONFIG['patience']
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 50)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        print(f"Training Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
        
        # Validate
        val_loss, val_acc, val_f1 = validate_epoch(
            model, val_loader, criterion, device, class_names
        )
        print(f"Validation Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}, F1: {val_f1:.4f}")
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save checkpoint
        checkpoint_path = os.path.join(
            save_dir, 
            f'{model_name}_epoch_{epoch+1}.pth'
        )
        save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_path)
        
        # Save best model
        if val_loss < best_val_loss or val_acc > best_accuracy:
            best_val_loss = min(val_loss, best_val_loss)
            best_accuracy = max(val_acc, best_accuracy)
            best_path = os.path.join(save_dir, f'{model_name}_best.pth')
            save_checkpoint(model, optimizer, epoch, val_loss, best_path)
            print(f"✓ New best model saved (val_loss: {val_loss:.4f}, acc: {val_acc:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break
    
    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train classification model")
    parser.add_argument('--dataset', type=str, required=True, 
                       help='Dataset type (DCCL, SIPaKMeD, MobileODT, TCGA_CESC)')
    parser.add_argument('--data-root', type=str, required=True, 
                       help='Root directory of dataset')
    parser.add_argument('--model', type=str, default='resnet50', 
                       choices=['resnet50', 'inception_v3'],
                       help='Model architecture')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--save-dir', type=str, default='checkpoints', help='Save directory')
    
    args = parser.parse_args()
    
    # Import dataset classes
    from ..data import (
        DCCLDataset, SIPaKMeDDataset, MobileODTDataset, TCGACESCDataset
    )
    
    # Select dataset
    dataset_map = {
        'DCCL': DCCLDataset,
        'SIPaKMeD': SIPaKMeDDataset,
        'MobileODT': MobileODTDataset,
        'TCGA_CESC': TCGACESCDataset
    }
    
    DatasetClass = dataset_map[args.dataset]
    
    # Load datasets with transforms
    train_transforms = get_training_transforms()
    val_transforms = get_validation_transforms()
    
    train_dataset = DatasetClass(
        root_dir=args.data_root,
        split='train',
        transform=train_transforms
    )
    
    val_dataset = DatasetClass(
        root_dir=args.data_root,
        split='val',
        transform=val_transforms
    )
    
    # Train
    train_classifier_model(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        model_name=args.model,
        num_classes=len(train_dataset.class_to_idx),
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        save_dir=args.save_dir
    )
