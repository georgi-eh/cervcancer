"""
Training script for cervical cancer diagnosis models
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import sys

# Add parent directory to path to allow running from anywhere
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, parent_dir)

from diagnosis_agent.config import (
    NUM_EPOCHS, LEARNING_RATE, BATCH_SIZE, DEVICE, WEIGHTS_DIR
)
from diagnosis_agent.data.datasets import (
    load_dccl_dataset, load_sipakmed_dataset, load_mobileodt_dataset,
    create_dataloaders
)
from diagnosis_agent.models.classifier import get_classifier
from diagnosis_agent.models.unet import get_unet


def train_classifier(train_loader, val_loader, num_epochs=NUM_EPOCHS, 
                     learning_rate=LEARNING_RATE, device=DEVICE):
    """
    Train the classifier model
    
    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        device: Device to train on
    """
    print("=" * 60)
    print("Training Classifier Model")
    print("=" * 60)
    
    # Initialize model
    model = get_classifier()
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                      factor=0.5, patience=5)
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for batch in pbar:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]"):
                images = batch['image'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(WEIGHTS_DIR, exist_ok=True)
            save_path = os.path.join(WEIGHTS_DIR, 'classifier.pth')
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ Best model saved to {save_path}")
    
    print("\nClassifier training complete!")


def train_segmentation(train_loader, val_loader, num_epochs=NUM_EPOCHS,
                       learning_rate=LEARNING_RATE, device=DEVICE):
    """
    Train the segmentation model
    
    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        device: Device to train on
    """
    print("=" * 60)
    print("Training Segmentation Model")
    print("=" * 60)
    
    # Initialize model
    model = get_unet(n_classes=1)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                      factor=0.5, patience=5)
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        skipped_batches = 0
        processed_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for batch in pbar:
            images = batch['image'].to(device)
            
            # Skip if no masks available
            if 'mask' not in batch:
                skipped_batches += 1
                continue
            
            masks = batch['mask'].to(device).float().unsqueeze(1)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            processed_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        if processed_batches == 0:
            print(f"  Warning: No batches with masks in epoch {epoch+1}")
            continue
        
        train_loss /= processed_batches
        
        if skipped_batches > 0:
            print(f"  Note: Skipped {skipped_batches} batches without masks")
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]"):
                images = batch['image'].to(device)
                
                if 'mask' not in batch:
                    continue
                
                masks = batch['mask'].to(device).float().unsqueeze(1)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                val_batches += 1
        
        if val_batches == 0:
            print(f"  Warning: No validation batches with masks in epoch {epoch+1}")
            continue
        
        val_loss /= val_batches
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(WEIGHTS_DIR, exist_ok=True)
            save_path = os.path.join(WEIGHTS_DIR, 'unet.pth')
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ Best model saved to {save_path}")
    
    print("\nSegmentation training complete!")


def main():
    parser = argparse.ArgumentParser(description='Train cervical cancer diagnosis models')
    parser.add_argument('--dataset', type=str, required=True,
                       choices=['dccl', 'sipakmed', 'mobileodt'],
                       help='Dataset to use for training')
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to dataset directory')
    parser.add_argument('--model', type=str, default='both',
                       choices=['classifier', 'segmentation', 'both'],
                       help='Which model to train')
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS,
                       help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=LEARNING_RATE,
                       help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE,
                       help='Batch size')
    parser.add_argument('--device', type=str, default=DEVICE,
                       help='Device to train on (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    print(f"\nLoading {args.dataset.upper()} dataset from {args.data_path}...")
    
    if args.dataset == 'dccl':
        train_dataset, val_dataset, test_dataset = load_dccl_dataset(args.data_path)
    elif args.dataset == 'sipakmed':
        train_dataset, val_dataset, test_dataset = load_sipakmed_dataset(args.data_path)
    elif args.dataset == 'mobileodt':
        train_dataset, val_dataset, test_dataset = load_mobileodt_dataset(args.data_path)
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset, batch_size=args.batch_size
    )
    
    print(f"Dataset loaded:")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    
    # Train models
    if args.model in ['classifier', 'both']:
        train_classifier(train_loader, val_loader, 
                        num_epochs=args.epochs,
                        learning_rate=args.lr,
                        device=device)
    
    if args.model in ['segmentation', 'both']:
        train_segmentation(train_loader, val_loader,
                          num_epochs=args.epochs,
                          learning_rate=args.lr,
                          device=device)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Model weights saved to: {WEIGHTS_DIR}")


if __name__ == '__main__':
    main()
