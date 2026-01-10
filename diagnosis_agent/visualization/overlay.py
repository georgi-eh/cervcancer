"""
Visualization and overlay generation for risk regions
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from PIL import Image

from ..config import (
    OVERLAY_ALPHA, COLORMAP, COLORS,
    RISK_THRESHOLDS
)

# Small epsilon value to prevent division by zero
EPSILON = 1e-8


def create_heatmap(segmentation_mask, colormap=COLORMAP):
    """
    Create heatmap from segmentation mask
    
    Args:
        segmentation_mask: numpy array (H, W) with values 0-1
        colormap: Matplotlib colormap name
        
    Returns:
        numpy array: RGB heatmap (H, W, 3)
    """
    # Normalize mask to 0-1
    mask_norm = (segmentation_mask - segmentation_mask.min()) / \
                (segmentation_mask.max() - segmentation_mask.min() + EPSILON)
    
    # Apply colormap
    cmap = cm.get_cmap(colormap)
    heatmap = cmap(mask_norm)
    
    # Convert to RGB (remove alpha channel)
    heatmap_rgb = (heatmap[:, :, :3] * 255).astype(np.uint8)
    
    return heatmap_rgb


def overlay_heatmap(image, heatmap, alpha=OVERLAY_ALPHA):
    """
    Overlay heatmap on image
    
    Args:
        image: numpy array (H, W, 3) - original image
        heatmap: numpy array (H, W, 3) - heatmap
        alpha: Transparency of overlay (0-1)
        
    Returns:
        numpy array: Image with heatmap overlay
    """
    # Resize heatmap to match image if needed
    if image.shape[:2] != heatmap.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Blend images
    overlaid = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
    
    return overlaid


def get_risk_color(risk_score):
    """
    Get color for risk score
    
    Args:
        risk_score: Risk score (0-100)
        
    Returns:
        tuple: RGB color
    """
    if risk_score <= RISK_THRESHOLDS['low'][1]:
        return COLORS['low']
    elif risk_score <= RISK_THRESHOLDS['moderate'][1]:
        return COLORS['moderate']
    elif risk_score <= RISK_THRESHOLDS['high'][1]:
        return COLORS['high']
    else:
        return COLORS['very_high']


def find_contours(mask, min_area=100):
    """
    Find contours in binary mask
    
    Args:
        mask: numpy array (H, W) - binary mask
        min_area: Minimum contour area to keep
        
    Returns:
        list: List of contours
    """
    # Ensure mask is uint8
    mask_uint8 = (mask * 255).astype(np.uint8)
    
    # Find contours
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, 
                                   cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter by area
    filtered_contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    
    return filtered_contours


def draw_contours(image, contours, color, thickness=2):
    """
    Draw contours on image
    
    Args:
        image: numpy array (H, W, 3)
        contours: List of contours
        color: RGB color tuple
        thickness: Line thickness
        
    Returns:
        numpy array: Image with contours drawn
    """
    result = image.copy()
    cv2.drawContours(result, contours, -1, color, thickness)
    return result


def draw_bounding_boxes(image, contours, color, thickness=2):
    """
    Draw bounding boxes around contours
    
    Args:
        image: numpy array (H, W, 3)
        contours: List of contours
        color: RGB color tuple
        thickness: Line thickness
        
    Returns:
        numpy array: Image with bounding boxes
    """
    result = image.copy()
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(result, (x, y), (x + w, y + h), color, thickness)
    
    return result


def create_annotated_image(original_image, segmentation_mask, risk_score, 
                          show_contours=True, show_heatmap=True):
    """
    Create annotated image with risk regions highlighted
    
    Args:
        original_image: PIL Image or numpy array - original image
        segmentation_mask: numpy array (H, W) - segmentation mask (0-1)
        risk_score: Risk score (0-100)
        show_contours: Whether to show contours/bounding boxes
        show_heatmap: Whether to show heatmap overlay
        
    Returns:
        numpy array: Annotated image
    """
    # Convert to numpy if PIL Image
    if isinstance(original_image, Image.Image):
        image = np.array(original_image)
    else:
        image = original_image.copy()
    
    # Ensure RGB
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Resize mask to match image
    if segmentation_mask.shape[:2] != image.shape[:2]:
        mask_resized = cv2.resize(segmentation_mask, 
                                 (image.shape[1], image.shape[0]),
                                 interpolation=cv2.INTER_LINEAR)
    else:
        mask_resized = segmentation_mask
    
    result = image.copy()
    
    # Add heatmap overlay
    if show_heatmap:
        heatmap = create_heatmap(mask_resized)
        result = overlay_heatmap(result, heatmap)
    
    # Add contours/bounding boxes
    if show_contours:
        # Create binary mask for contours
        binary_mask = (mask_resized > 0.5).astype(np.uint8)
        
        # Find contours
        contours = find_contours(binary_mask, min_area=100)
        
        # Get color based on risk score
        color = get_risk_color(risk_score)
        
        # Draw bounding boxes
        if contours:
            result = draw_bounding_boxes(result, contours, color, thickness=3)
    
    return result


def add_risk_info_to_image(image, risk_score, risk_category, recommendation):
    """
    Add risk information text to image
    
    Args:
        image: numpy array (H, W, 3)
        risk_score: Risk score (0-100)
        risk_category: Risk category string
        recommendation: Recommendation string
        
    Returns:
        numpy array: Image with text overlay
    """
    result = image.copy()
    h, w = result.shape[:2]
    
    # Create info panel at the top
    panel_height = 150
    panel = np.ones((panel_height, w, 3), dtype=np.uint8) * 240
    
    # Add text to panel
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = get_risk_color(risk_score)
    
    # Risk score
    text = f"Risk Score: {int(risk_score)}/100"
    cv2.putText(panel, text, (20, 40), font, 0.8, color, 2)
    
    # Risk category
    text = f"Category: {risk_category}"
    cv2.putText(panel, text, (20, 80), font, 0.7, (0, 0, 0), 2)
    
    # Recommendation (truncate if too long)
    if len(recommendation) > 50:
        recommendation = recommendation[:47] + "..."
    text = f"Rec: {recommendation}"
    cv2.putText(panel, text, (20, 120), font, 0.6, (0, 0, 0), 1)
    
    # Combine panel and image
    result = np.vstack([panel, result])
    
    return result


def save_visualization(image, output_path):
    """
    Save visualization to file
    
    Args:
        image: numpy array (H, W, 3)
        output_path: Path to save image
    """
    # Convert RGB to BGR for OpenCV
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, image_bgr)
