"""
Dataset loaders for cervical cancer imaging datasets.
Supports DCCL, SIPaKMeD, MobileODT, and TCGA-CESC datasets.
"""
import os
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader


class CervicalImageDataset(Dataset):
    """
    Generic dataset for cervical imaging.
    
    Args:
        image_paths (list): List of image file paths
        labels (list): List of labels (can be None for unlabeled data)
        transform: Optional transform to apply to images
        class_to_idx (dict): Mapping from class names to indices
    """
    
    def __init__(self, image_paths, labels=None, transform=None, class_to_idx=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.class_to_idx = class_to_idx
        
        if labels is not None:
            assert len(image_paths) == len(labels), "Mismatch between images and labels"
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        
        # Apply transform
        if self.transform:
            image = self.transform(image)
        
        # Get label
        if self.labels is not None:
            label = self.labels[idx]
            if isinstance(label, str) and self.class_to_idx:
                label = self.class_to_idx[label]
            return image, label
        else:
            return image


class DCCLDataset(CervicalImageDataset):
    """
    Deep Cervical Cytology Lesions (DCCL) dataset.
    14,432 images of cervical cytology.
    
    Args:
        root_dir (str): Root directory of DCCL dataset
        split (str): 'train', 'val', or 'test'
        transform: Optional transform to apply
    """
    
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = Path(root_dir)
        self.split = split
        
        # Load metadata
        metadata_file = self.root_dir / f"{split}.csv"
        if metadata_file.exists():
            df = pd.read_csv(metadata_file)
            image_paths = [self.root_dir / row['image_path'] for _, row in df.iterrows()]
            labels = df['label'].tolist()
        else:
            # Fallback: scan directory structure
            image_paths, labels = self._scan_directory()
        
        # Class mapping
        class_to_idx = {
            'NILM': 0, 'ASC-US': 1, 'LSIL': 2, 'ASC-H': 3,
            'HSIL': 4, 'AGC': 5, 'AIS': 6, 'SCC': 7
        }
        
        super().__init__(image_paths, labels, transform, class_to_idx)
    
    def _scan_directory(self):
        """Scan directory for images organized by class."""
        image_paths = []
        labels = []
        
        for class_dir in self.root_dir.iterdir():
            if class_dir.is_dir() and class_dir.name != self.split:
                for img_path in class_dir.glob('*.png'):
                    image_paths.append(img_path)
                    labels.append(class_dir.name)
        
        return image_paths, labels


class SIPaKMeDDataset(CervicalImageDataset):
    """
    SIPaKMeD dataset.
    996 images in 5 categories.
    
    Args:
        root_dir (str): Root directory of SIPaKMeD dataset
        split (str): 'train', 'val', or 'test'
        transform: Optional transform to apply
    """
    
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = Path(root_dir)
        self.split = split
        
        # SIPaKMeD has 5 classes
        class_to_idx = {
            'Superficial-Intermediate': 0,
            'Parabasal': 1,
            'Koilocytotic': 2,
            'Dyskeratotic': 3,
            'Metaplastic': 4
        }
        
        # Load images
        image_paths, labels = self._load_data()
        
        super().__init__(image_paths, labels, transform, class_to_idx)
    
    def _load_data(self):
        """Load SIPaKMeD data."""
        image_paths = []
        labels = []
        
        for class_name in os.listdir(self.root_dir):
            class_path = self.root_dir / class_name
            if class_path.is_dir():
                for img_file in class_path.glob('*.bmp'):
                    image_paths.append(img_file)
                    labels.append(class_name)
        
        return image_paths, labels


class MobileODTDataset(CervicalImageDataset):
    """
    MobileODT colposcopy dataset.
    
    Args:
        root_dir (str): Root directory of MobileODT dataset
        split (str): 'train', 'val', or 'test'
        transform: Optional transform to apply
    """
    
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = Path(root_dir)
        self.split = split
        
        # Load data
        image_paths, labels = self._load_data()
        
        # Class mapping (Type 1, 2, 3)
        class_to_idx = {'Type_1': 0, 'Type_2': 1, 'Type_3': 2}
        
        super().__init__(image_paths, labels, transform, class_to_idx)
    
    def _load_data(self):
        """Load MobileODT colposcopy images."""
        image_paths = []
        labels = []
        
        split_dir = self.root_dir / self.split
        if split_dir.exists():
            for type_dir in split_dir.iterdir():
                if type_dir.is_dir():
                    for img_file in type_dir.glob('*.jpg'):
                        image_paths.append(img_file)
                        labels.append(type_dir.name)
        
        return image_paths, labels


class TCGACESCDataset(CervicalImageDataset):
    """
    TCGA-CESC histopathology dataset.
    
    Args:
        root_dir (str): Root directory of TCGA-CESC dataset
        split (str): 'train', 'val', or 'test'
        transform: Optional transform to apply
    """
    
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = Path(root_dir)
        self.split = split
        
        # Load data
        image_paths, labels = self._load_data()
        
        # Binary classification (normal vs tumor)
        class_to_idx = {'normal': 0, 'tumor': 1}
        
        super().__init__(image_paths, labels, transform, class_to_idx)
    
    def _load_data(self):
        """Load TCGA-CESC histopathology images."""
        image_paths = []
        labels = []
        
        split_dir = self.root_dir / self.split
        if split_dir.exists():
            for label_dir in split_dir.iterdir():
                if label_dir.is_dir():
                    for img_file in label_dir.glob('*.png'):
                        image_paths.append(img_file)
                        labels.append(label_dir.name)
        
        return image_paths, labels


class SegmentationDataset(Dataset):
    """
    Dataset for segmentation tasks (image + mask pairs).
    
    Args:
        image_paths (list): List of image file paths
        mask_paths (list): List of mask file paths
        transform: Optional transforms to apply
    """
    
    def __init__(self, image_paths, mask_paths, transform=None):
        assert len(image_paths) == len(mask_paths), "Mismatch between images and masks"
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image and mask
        image = Image.open(self.image_paths[idx]).convert('RGB')
        mask = Image.open(self.mask_paths[idx]).convert('L')
        
        # Apply transforms
        if self.transform:
            if isinstance(self.transform, dict):
                image = self.transform['image'](image)
                mask = self.transform['mask'](mask)
            else:
                # Same transform for both
                seed = np.random.randint(2147483647)
                np.random.seed(seed)
                torch.manual_seed(seed)
                image = self.transform(image)
                np.random.seed(seed)
                torch.manual_seed(seed)
                mask = self.transform(mask)
        
        return image, mask


def create_dataloader(dataset, batch_size=32, shuffle=True, num_workers=4):
    """
    Create a DataLoader for a dataset.
    
    Args:
        dataset: PyTorch Dataset
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
    
    Returns:
        DataLoader: PyTorch DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
