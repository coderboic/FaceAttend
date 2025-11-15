#!/usr/bin/env python3
"""
Analyze face detection confidence vs image quality metrics
Measures blur, contrast, and brightness to correlate with confidence scores
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

def calculate_laplacian_blur(image):
    """Calculate Laplacian variance (blur metric) - higher = sharper"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return laplacian.var()

def calculate_contrast(image):
    """Calculate image contrast using standard deviation"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray.std()

def calculate_brightness(image):
    """Calculate average brightness"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray.mean()

def analyze_image_quality(image_path):
    """Analyze quality metrics for detected faces"""
    try:
        from scripts.face_detection import MTCNNDetector

        print("\n" + "="*80)
        print(f"ANALYZING IMAGE QUALITY vs DETECTION CONFIDENCE")
        print("="*80)

        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Error: Could not load image")
            return

        print(f"\n📷 Image: {os.path.basename(image_path)}")
        print(f"   Size: {image.shape[1]}×{image.shape[0]} pixels")

        # Overall image metrics
        overall_blur = calculate_laplacian_blur(image)
        overall_contrast = calculate_contrast(image)
        overall_brightness = calculate_brightness(image)

        print(f"\n📊 OVERALL IMAGE METRICS:")
        print(f"   • Blur (Laplacian Variance): {overall_blur:.2f} (lower = more blurry)")
        print(f"   • Contrast (Std Dev): {overall_contrast:.2f} (lower = lower contrast)")
        print(f"   • Brightness (Mean): {overall_brightness:.2f} (0-255 scale)")

        # Detect faces
        print(f"\n🚀 Running MTCNN detection...\n")
        detector = MTCNNDetector(device='cpu')
        results = detector.detect_faces(image)

        num_faces = results['num_faces']
        if num_faces == 0:
            print("⚠️  No faces detected")
            return

        boxes = results['boxes']
        scores = results['scores']

        print(f"\n📋 FACE-LEVEL ANALYSIS:\n")
        print(f"{'Face':<6} {'Conf%':<8} {'Blur':<10} {'Contrast':<10} {'Brightness':<12} {'Quality':<12}")
        print("-" * 80)

        for i in range(num_faces):
            x, y, w, h = boxes[i].astype(int)
            score = scores[i]

            # Extract face region
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(image.shape[1], x + w), min(image.shape[0], y + h)
            face_region = image[y1:y2, x1:x2]

            if face_region.size == 0:
                continue

            # Calculate metrics for face region
            face_blur = calculate_laplacian_blur(face_region)
            face_contrast = calculate_contrast(face_region)
            face_brightness = calculate_brightness(face_region)

            # Simple quality score based on blur and contrast
            quality_score = (face_blur / (overall_blur + 1)) * (face_contrast / (overall_contrast + 1))
            quality_label = "✓ Good" if quality_score > 0.5 else "⚠️ Fair" if quality_score > 0.2 else "❌ Poor"

            print(f"#{i+1:<5} {score*100:<7.2f} {face_blur:<10.2f} {face_contrast:<10.2f} {face_brightness:<12.2f} {quality_label:<12}")

        print("\n" + "="*80)
        print("INTERPRETATION:")
        print("="*80)
        print("• Blur (Laplacian Variance): 0-100 = very blurry, 100+ = sharp, 500+ = very sharp")
        print("• Contrast: 0-50 = low, 50-100 = medium, 100+ = high")
        print("• Confidence: Should correlate with blur and contrast")
        print("• If confidence is high but blur/contrast is low → model is over-confident")
        print("="*80 + "\n")

    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Test on all available images
    images = [
        '/home/rishabh/Desktop/projects/attendance_system_Self/test.jpg',
        '/home/rishabh/Desktop/projects/attendance_system_Self/test1.jpg',
        '/home/rishabh/Desktop/projects/attendance_system_Self/test2.jpg',
        '/home/rishabh/Desktop/projects/attendance_system_Self/group.jpg',
    ]

    for img_path in images:
        if os.path.exists(img_path):
            analyze_image_quality(img_path)
        else:
            print(f"⚠️  Image not found: {img_path}")
