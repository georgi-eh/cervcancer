"""
Visualization utilities for diagnosis results.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import torch


def create_heatmap(image, attention_map, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """
    Create a heatmap overlay on the original image.
    
    Args:
        image: Original image (numpy array, RGB)
        attention_map: Attention/probability map (numpy array, single channel)
        alpha: Transparency of heatmap overlay
        colormap: OpenCV colormap to use
    
    Returns:
        numpy.ndarray: Image with heatmap overlay
    """
    # Normalize attention map to 0-255
    if attention_map.max() > 1.0:
        attention_map = attention_map / attention_map.max()
    heatmap = (attention_map * 255).astype(np.uint8)
    
    # Resize heatmap to match image size
    if heatmap.shape[:2] != image.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap(heatmap, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Overlay on original image
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
    
    return overlay


def visualize_segmentation(image, mask, alpha=0.5, color=(255, 0, 0)):
    """
    Visualize segmentation mask on original image.
    
    Args:
        image: Original image (numpy array, RGB)
        mask: Binary segmentation mask (numpy array)
        alpha: Transparency of mask overlay
        color: Color for mask (RGB tuple)
    
    Returns:
        numpy.ndarray: Image with segmentation overlay
    """
    # Convert mask to binary
    if mask.max() <= 1.0:
        mask = (mask > 0.5).astype(np.uint8)
    else:
        mask = (mask > 127).astype(np.uint8)
    
    # Resize mask to match image
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
    
    # Create colored mask
    colored_mask = np.zeros_like(image)
    colored_mask[mask > 0] = color
    
    # Overlay on original image
    overlay = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
    
    return overlay


def visualize_classification_results(image, predictions, class_names, top_k=3):
    """
    Visualize classification results with bar chart.
    
    Args:
        image: Original image
        predictions: Prediction probabilities (numpy array)
        class_names: List of class names
        top_k: Number of top predictions to show
    
    Returns:
        matplotlib.figure.Figure: Figure with image and predictions
    """
    # Get top-k predictions
    top_indices = np.argsort(predictions)[-top_k:][::-1]
    top_probs = predictions[top_indices]
    top_classes = [class_names[i] for i in top_indices]
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Show image
    ax1.imshow(image)
    ax1.axis('off')
    ax1.set_title('Input Image')
    
    # Show predictions
    colors = plt.cm.RdYlGn(top_probs)
    ax2.barh(range(top_k), top_probs, color=colors)
    ax2.set_yticks(range(top_k))
    ax2.set_yticklabels(top_classes)
    ax2.set_xlabel('Confidence')
    ax2.set_xlim([0, 1])
    ax2.set_title('Top Predictions')
    
    # Add percentage labels
    for i, (prob, cls) in enumerate(zip(top_probs, top_classes)):
        ax2.text(prob + 0.02, i, f'{prob*100:.1f}%', va='center')
    
    plt.tight_layout()
    return fig


def visualize_diagnosis_results(image, segmentation_mask, classification_probs, 
                                class_names, biopsy_recommended=False):
    """
    Comprehensive visualization of diagnosis results.
    
    Args:
        image: Original image (numpy array, RGB)
        segmentation_mask: Segmentation mask
        classification_probs: Classification probabilities
        class_names: List of class names
        biopsy_recommended: Whether biopsy is recommended
    
    Returns:
        matplotlib.figure.Figure: Comprehensive diagnosis visualization
    """
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # Original image
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(image)
    ax1.set_title('Original Image', fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    # Segmentation overlay
    ax2 = fig.add_subplot(gs[0, 1])
    seg_overlay = visualize_segmentation(image, segmentation_mask)
    ax2.imshow(seg_overlay)
    ax2.set_title('Segmentation Results', fontsize=12, fontweight='bold')
    ax2.axis('off')
    
    # Heatmap
    ax3 = fig.add_subplot(gs[0, 2])
    heatmap = create_heatmap(image, segmentation_mask)
    ax3.imshow(heatmap)
    ax3.set_title('Attention Heatmap', fontsize=12, fontweight='bold')
    ax3.axis('off')
    
    # Classification results
    ax4 = fig.add_subplot(gs[1, :2])
    top_k = min(5, len(class_names))
    top_indices = np.argsort(classification_probs)[-top_k:][::-1]
    top_probs = classification_probs[top_indices]
    top_classes = [class_names[i] for i in top_indices]
    
    colors = plt.cm.RdYlGn(top_probs)
    bars = ax4.barh(range(top_k), top_probs, color=colors)
    ax4.set_yticks(range(top_k))
    ax4.set_yticklabels(top_classes, fontsize=10)
    ax4.set_xlabel('Confidence', fontsize=11)
    ax4.set_xlim([0, 1])
    ax4.set_title('Classification Results (Bethesda System)', fontsize=12, fontweight='bold')
    
    for i, (prob, cls) in enumerate(zip(top_probs, top_classes)):
        ax4.text(prob + 0.02, i, f'{prob*100:.1f}%', va='center', fontsize=10)
    
    # Summary
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')
    
    predicted_class = class_names[np.argmax(classification_probs)]
    confidence = classification_probs.max()
    
    summary_text = f"""
    DIAGNOSIS SUMMARY
    {'='*30}
    
    Primary Classification:
    {predicted_class}
    
    Confidence:
    {confidence*100:.2f}%
    
    Biopsy Recommended:
    {'YES' if biopsy_recommended else 'NO'}
    
    {'='*30}
    """
    
    ax5.text(0.1, 0.5, summary_text, fontsize=10, verticalalignment='center',
             family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    return fig


def save_visualization(fig, save_path):
    """
    Save visualization figure to file.
    
    Args:
        fig: Matplotlib figure
        save_path: Path to save file
    """
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Visualization saved to {save_path}")


def visualize_batch_predictions(images, true_labels, pred_labels, class_names, 
                                num_samples=16):
    """
    Visualize a batch of predictions.
    
    Args:
        images: Batch of images (tensor or numpy)
        true_labels: True labels
        pred_labels: Predicted labels
        class_names: List of class names
        num_samples: Number of samples to show
    
    Returns:
        matplotlib.figure.Figure: Grid of predictions
    """
    num_samples = min(num_samples, len(images))
    grid_size = int(np.ceil(np.sqrt(num_samples)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(15, 15))
    axes = axes.flatten()
    
    for i in range(num_samples):
        # Get image
        img = images[i]
        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy()
        
        # Handle different image formats
        if img.shape[0] == 3:  # CHW -> HWC
            img = np.transpose(img, (1, 2, 0))
        
        # Denormalize if needed
        if img.min() < 0:
            img = (img - img.min()) / (img.max() - img.min())
        
        # Display
        axes[i].imshow(img)
        
        true_label = class_names[true_labels[i]]
        pred_label = class_names[pred_labels[i]]
        
        color = 'green' if true_labels[i] == pred_labels[i] else 'red'
        axes[i].set_title(f'True: {true_label}\nPred: {pred_label}', 
                         color=color, fontsize=8)
        axes[i].axis('off')
    
    # Hide empty subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    return fig
