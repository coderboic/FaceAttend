# Image pyramid generation for multi-scale face detection

import cv2
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from config import SCALE_FACTOR, MIN_FACE_SIZE, P_NET_SIZE


def build_image_pyramid(image, min_face_size=MIN_FACE_SIZE, scale_factor=SCALE_FACTOR):
    """
    Build multi-scale image pyramid for detecting faces of different sizes.
    Returns list of (scaled_image, scale) tuples.
    """
    height, width = image.shape[:2]
    min_dimension = min(height, width)
    
    # Calculate base scale: makes min_face_size equal to P_NET_SIZE
    m = P_NET_SIZE / min_face_size
    min_dim_scaled = min_dimension * m
    
    # Generate scales
    scales = []
    current_scale = m
    while min_dim_scaled >= P_NET_SIZE:
        scales.append(current_scale)
        current_scale = current_scale * scale_factor
        min_dim_scaled = min_dimension * current_scale
    
    # Create scaled images
    pyramid = []
    for scale in scales:
        new_width = int(width * scale)
        new_height = int(height * scale)
        scaled_image = cv2.resize(image, (new_width, new_height))
        pyramid.append((scaled_image, scale))
    
    return pyramid


def print_pyramid_info(pyramid):
    """Print pyramid level information for debugging"""
    print("Image Pyramid Information:")
    print("=" * 50)
    print(f"Total pyramid levels: {len(pyramid)}\n")
    
    for idx, (scaled_image, scale) in enumerate(pyramid):
        height, width = scaled_image.shape[:2]
        detected_face_size = P_NET_SIZE / scale
        print(f"Level {idx}: {height}x{width}, scale={scale:.3f}, detects ~{detected_face_size:.0f}px faces")
