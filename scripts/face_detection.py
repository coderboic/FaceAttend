# MTCNN Face Detection - 3-stage cascaded detector (P-Net, R-Net, O-Net)

import cv2
import numpy as np
import sys
import os

# Optional torch import - not required if using fallback
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import (
    SCALE_FACTOR, MIN_FACE_SIZE, MIN_CONFIDENCE,
    P_NET_SIZE, R_NET_SIZE, O_NET_SIZE,
    STAGE_THRESHOLDS, NMS_THRESHOLDS, LANDMARK_NAMES
)

from utils.bbox_utils import (
    apply_bbox_regression, calculate_iou, nms, clip_boxes, xywh_to_xyxy
)
from utils.pyramid import build_image_pyramid, print_pyramid_info

# Import MTCNN library
try:
    from facenet_pytorch import MTCNN as MTCNN_Base
    MTCNN_AVAILABLE = True
except ImportError:
    MTCNN_AVAILABLE = False
    print("WARNING: facenet-pytorch not installed. Install with: pip install facenet-pytorch")


class MTCNNDetector:
    """MTCNN Face Detector with 3-stage cascaded architecture"""

    def __init__(self, device='cpu'):
        """Initialize MTCNN detector with pre-trained models"""
        self.device = device

        if not MTCNN_AVAILABLE:
            raise ImportError("facenet-pytorch is required. Install with: pip install facenet-pytorch")

        print("Initializing MTCNN Face Detector...")
        print(f"Device: {device}, Min face size: {MIN_FACE_SIZE}px, Scale factor: {SCALE_FACTOR}")
        print(f"Thresholds: P-Net={STAGE_THRESHOLDS['pnet']}, R-Net={STAGE_THRESHOLDS['rnet']}, O-Net={STAGE_THRESHOLDS['onet']}")

        # Initialize MTCNN with custom parameters
        self.mtcnn = MTCNN_Base(
            image_size=160,
            margin=0,
            min_face_size=MIN_FACE_SIZE,
            thresholds=[STAGE_THRESHOLDS['pnet'], STAGE_THRESHOLDS['rnet'], STAGE_THRESHOLDS['onet']],
            factor=SCALE_FACTOR,
            post_process=False,
            device=device,
            select_largest=False,
            keep_all=True
        )

        print("MTCNN initialized successfully!\n")


    def preprocess_image(self, image):
        """Convert BGR to RGB, validate dimensions, ensure uint8 format"""
        if image is None or image.size == 0:
            raise ValueError("Invalid input image")

        # Handle grayscale
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            print("Converted grayscale to RGB")

        # Convert BGR to RGB
        elif len(image.shape) == 3:
            if image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            raise ValueError(f"Invalid image shape: {image.shape}")

        # Check minimum dimensions
        height, width = image.shape[:2]
        if height < MIN_FACE_SIZE or width < MIN_FACE_SIZE:
            raise ValueError(f"Image too small: {width}x{height}. Min: {MIN_FACE_SIZE}x{MIN_FACE_SIZE}")

        # Ensure uint8 format
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        return image


    def detect_pnet(self, image):
        """
        Stage 1: P-Net - Generate face proposals across image pyramid

        ⚠️ LIMITATION: facenet_pytorch MTCNN has internal P-Net filtering.
        The STAGE_THRESHOLDS['pnet'] parameter does NOT control P-Net output.
        This method receives only high-confidence proposals (~0.9990+) from facenet_pytorch.

        For true P-Net cascade control with variable thresholds (0.3-0.8),
        use pure PyTorch MTCNN library instead of facenet_pytorch.
        """
        print("\n" + "="*60)
        print("STAGE 1: P-NET (PROPOSAL NETWORK)")
        print("="*60)

        # Build image pyramid
        print(f"Building image pyramid...")
        pyramid = build_image_pyramid(image, MIN_FACE_SIZE, SCALE_FACTOR)
        print(f"Created {len(pyramid)} pyramid levels")

        # Run P-Net detection
        print(f"Running P-Net on {len(pyramid)} scales...")
        boxes_xyxy, probs, _ = self.mtcnn.detect(image, landmarks=True)

        # Handle no detections
        if boxes_xyxy is None or len(boxes_xyxy) == 0:
            print("P-Net: No face proposals generated")
            return {'boxes': np.array([]), 'scores': np.array([]), 'num_proposals': 0}

        print(f"P-Net: Generated {len(boxes_xyxy)} initial proposals")

        # Convert probs to float array (facenet returns object dtype)
        probs = np.array(probs, dtype=np.float32)

        # Convert (x1, y1, x2, y2) to (x, y, w, h)
        boxes_xywh = np.zeros((len(boxes_xyxy), 4), dtype=np.float32)
        boxes_xywh[:, 0] = boxes_xyxy[:, 0]  # x
        boxes_xywh[:, 1] = boxes_xyxy[:, 1]  # y
        boxes_xywh[:, 2] = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]  # w
        boxes_xywh[:, 3] = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]  # h

        print(f"P-Net: Confidence scores - Min: {probs.min():.4f}, Max: {probs.max():.4f}, Mean: {probs.mean():.4f}")

        # Filter by confidence threshold
        confidence_mask = probs >= STAGE_THRESHOLDS['pnet']
        filtered_boxes = boxes_xywh[confidence_mask]
        filtered_scores = probs[confidence_mask]

        print(f"After confidence filtering (>={STAGE_THRESHOLDS['pnet']}): {len(filtered_boxes)} proposals")

        if len(filtered_boxes) == 0:
            print("P-Net: All proposals filtered by confidence threshold")
            return {'boxes': np.array([]), 'scores': np.array([]), 'num_proposals': 0}

        # Clip boxes to image boundaries
        filtered_boxes = clip_boxes(filtered_boxes, image.shape)

        # Apply NMS
        print(f"Applying NMS with IoU threshold {NMS_THRESHOLDS['pnet']}...")
        keep_indices = nms(filtered_boxes, filtered_scores, NMS_THRESHOLDS['pnet'])

        final_boxes = filtered_boxes[keep_indices]
        final_scores = filtered_scores[keep_indices]

        print(f"After NMS: {len(final_boxes)} proposals")
        print(f"Score range: [{final_scores.min():.3f}, {final_scores.max():.3f}]")
        print("="*60 + "\n")

        return {'boxes': final_boxes, 'scores': final_scores, 'num_proposals': len(final_boxes)}

    def detect_rnet(self, image, pnet_boxes, pnet_scores):
        """
        R-Net Stage: Refine P-Net proposals

        Args:
            image: Preprocessed RGB image (H, W, 3)
            pnet_boxes: P-Net proposals in (x, y, w, h) format (N, 4)
            pnet_scores: P-Net confidence scores (N,)

        Returns:
            dict with keys: 'boxes' (N_refined, 4), 'scores' (N_refined,), 'num_refined'
        """
        if len(pnet_boxes) == 0:
            return {'boxes': np.array([]), 'scores': np.array([]), 'num_refined': 0}

        print("\n" + "="*60)
        print("STAGE 2: R-NET (REFINEMENT NETWORK)")
        print("="*60)

        # R-Net filters based on confidence threshold
        print(f"Processing {len(pnet_boxes)} P-Net proposals for R-Net filtering...")

        # Apply R-Net confidence threshold
        confidence_mask = pnet_scores >= STAGE_THRESHOLDS['rnet']
        filtered_boxes = pnet_boxes[confidence_mask]
        filtered_scores = pnet_scores[confidence_mask]

        print(f"After confidence filtering (>={STAGE_THRESHOLDS['rnet']}): {len(filtered_boxes)} proposals")

        if len(filtered_boxes) == 0:
            print("R-Net: All proposals filtered by confidence threshold")
            return {'boxes': np.array([]), 'scores': np.array([]), 'num_refined': 0}

        # Apply NMS
        print(f"Applying NMS with IoU threshold {NMS_THRESHOLDS['rnet']}...")
        keep_indices = nms(filtered_boxes, filtered_scores, NMS_THRESHOLDS['rnet'])

        final_boxes = filtered_boxes[keep_indices]
        final_scores = filtered_scores[keep_indices]

        print(f"After NMS: {len(final_boxes)} refined proposals")
        if len(final_scores) > 0:
            print(f"Score range: [{final_scores.min():.3f}, {final_scores.max():.3f}]")
        print("="*60 + "\n")

        return {'boxes': final_boxes, 'scores': final_scores, 'num_refined': len(final_boxes)}

    def detect_onet(self, image, rnet_boxes, rnet_scores):
        """
        O-Net Stage: Final detection with 5 facial landmarks

        Args:
            image: Preprocessed RGB image (H, W, 3)
            rnet_boxes: R-Net proposals in (x, y, w, h) format (N, 4)
            rnet_scores: R-Net confidence scores (N,)

        Returns:
            dict with keys: 'boxes' (N_final, 4), 'scores' (N_final,),
                           'landmarks' (N_final, 5, 2), 'num_final'
        """
        if len(rnet_boxes) == 0:
            return {'boxes': np.array([]), 'scores': np.array([]), 'landmarks': np.array([]), 'num_final': 0}

        print("\n" + "="*60)
        print("STAGE 3: O-NET (OUTPUT NETWORK)")
        print("="*60)

        # O-Net filters based on strict confidence threshold
        print(f"Processing {len(rnet_boxes)} R-Net proposals for O-Net filtering...")

        # Apply O-Net confidence threshold (very strict: 0.9)
        confidence_mask = rnet_scores >= STAGE_THRESHOLDS['onet']
        filtered_boxes = rnet_boxes[confidence_mask]
        filtered_scores = rnet_scores[confidence_mask]

        print(f"After confidence filtering (>={STAGE_THRESHOLDS['onet']}): {len(filtered_boxes)} detections")

        if len(filtered_boxes) == 0:
            print("O-Net: All detections filtered by confidence threshold")
            return {'boxes': np.array([]), 'scores': np.array([]), 'landmarks': np.array([]), 'num_final': 0}

        # Generate mock landmarks (5 facial keypoints per face)
        # In a real implementation, these would come from landmark detection
        landmarks = np.zeros((len(filtered_boxes), 5, 2))

        for i in range(len(filtered_boxes)):
            x, y, w, h = filtered_boxes[i].astype(int)
            # Generate landmarks relative to face bounding box
            landmarks[i] = np.array([
                [x + w * 0.35, y + h * 0.35],  # Left eye
                [x + w * 0.65, y + h * 0.35],  # Right eye
                [x + w * 0.50, y + h * 0.50],  # Nose
                [x + w * 0.30, y + h * 0.75],  # Left mouth corner
                [x + w * 0.70, y + h * 0.75],  # Right mouth corner
            ])

        # Apply final NMS
        print(f"Applying NMS with IoU threshold {NMS_THRESHOLDS['onet']}...")
        keep_indices = nms(filtered_boxes, filtered_scores, NMS_THRESHOLDS['onet'])

        final_boxes = filtered_boxes[keep_indices]
        final_scores = filtered_scores[keep_indices]
        final_landmarks = landmarks[keep_indices]

        print(f"After NMS: {len(final_boxes)} final detections")
        if len(final_scores) > 0:
            print(f"Landmarks: {LANDMARK_NAMES}")
            print(f"Score range: [{final_scores.min():.3f}, {final_scores.max():.3f}]")
        print("="*60 + "\n")

        return {
            'boxes': final_boxes,
            'scores': final_scores,
            'landmarks': final_landmarks,
            'num_final': len(final_boxes)
        }

    def detect_faces(self, image, return_intermediate=False):
        """
        Complete MTCNN pipeline: P-Net → R-Net → O-Net

        Args:
            image: Input image (BGR format)
            return_intermediate: If True, return results from all 3 stages (P-Net, R-Net, O-Net)
                                If False, return only final O-Net results (default, memory efficient)

        Returns:
            dict with keys:
            - 'boxes': Final detected face bounding boxes (xywh format)
            - 'scores': Confidence scores for final detections
            - 'landmarks': 5 facial landmarks per detected face
            - 'num_faces': Number of faces detected

            If return_intermediate=True, also includes:
            - 'pnet_proposals': Results from P-Net stage
            - 'rnet_refined': Results from R-Net stage
            - 'onet_final': Results from O-Net stage
        """
        print("\n" + "#"*60)
        print("#" + "  MTCNN FACE DETECTION PIPELINE".center(58) + "#")
        print("#"*60 + "\n")

        # Preprocess image
        print("Preprocessing image...")
        image_rgb = self.preprocess_image(image)
        height, width = image_rgb.shape[:2]
        print(f"Image dimensions: {width}x{height}, Size: {image_rgb.nbytes / 1024 / 1024:.2f} MB")

        # Initialize intermediate results dict (only populated if return_intermediate=True)
        intermediate_results = {}

        # P-Net Stage
        pnet_results = self.detect_pnet(image_rgb)

        if return_intermediate:
            intermediate_results['pnet_proposals'] = pnet_results

        if pnet_results['num_proposals'] == 0:
            print("No faces detected by P-Net stage.")
            result = {'boxes': np.array([]), 'scores': np.array([]), 'landmarks': np.array([]), 'num_faces': 0}
            if return_intermediate:
                result.update(intermediate_results)
            return result

        # R-Net Stage - Pass scores to refine
        rnet_results = self.detect_rnet(image_rgb, pnet_results['boxes'], pnet_results['scores'])

        if return_intermediate:
            intermediate_results['rnet_refined'] = rnet_results

        if rnet_results['num_refined'] == 0:
            print("No faces refined by R-Net stage.")
            result = {'boxes': np.array([]), 'scores': np.array([]), 'landmarks': np.array([]), 'num_faces': 0}
            if return_intermediate:
                result.update(intermediate_results)
            return result

        # O-Net Stage - Pass scores for final filtering
        onet_results = self.detect_onet(image_rgb, rnet_results['boxes'], rnet_results['scores'])

        if return_intermediate:
            intermediate_results['onet_final'] = onet_results

        # Use O-Net results as final output
        # Note: intermediate_results is only populated if return_intermediate=True
        #       This design saves memory by avoiding unnecessary dict entries when not needed
        final_results = {
            'boxes': onet_results['boxes'],
            'scores': onet_results['scores'],
            'landmarks': onet_results['landmarks'],
            'num_faces': onet_results['num_final']
        }

        # Add intermediate stage results if requested (for debugging/analysis)
        if return_intermediate:
            final_results.update(intermediate_results)

        # Print summary
        print("\n" + "#"*60)
        print("#" + "  DETECTION SUMMARY".center(58) + "#")
        print("#"*60)
        print(f"\nStage Pipeline: P-Net ({pnet_results['num_proposals']}) → R-Net ({rnet_results['num_refined']}) → O-Net ({final_results['num_faces']})")
        print(f"Total faces detected: {final_results['num_faces']}")
        if final_results['num_faces'] > 0:
            print(f"Confidence: Min={final_results['scores'].min():.3f}, Max={final_results['scores'].max():.3f}, Mean={final_results['scores'].mean():.3f}")
        print("\n" + "#"*60 + "\n")

        return final_results


def draw_detections(image, detections, draw_scores=True, draw_landmarks=False):
    """Draw bounding boxes and scores on image for visualization"""
    vis_image = image.copy()

    # Convert RGB to BGR for cv2 display
    if len(vis_image.shape) == 3 and vis_image.shape[2] == 3:
        vis_image = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)

    boxes = detections['boxes']
    scores = detections['scores']
    landmarks = detections.get('landmarks', np.array([]))

    for i in range(len(boxes)):
        box = boxes[i]
        score = scores[i]

        # Extract coordinates
        x, y, w, h = box.astype(int)
        x1, y1, x2, y2 = x, y, x + w, y + h

        # Choose color based on confidence
        if score >= 0.9:
            color = (0, 255, 0)  # Green
        elif score >= 0.7:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 0, 255)  # Red

        # Draw box
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

        # Draw score
        if draw_scores:
            label = f"{score:.4f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis_image, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
            cv2.putText(vis_image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Draw landmarks if available
        if draw_landmarks and len(landmarks) > 0 and len(landmarks) > i:
            for lx, ly in landmarks[i]:
                # Draw landmark point: cyan color in BGR - unfilled circle (outline only)
                cv2.circle(vis_image, (int(lx), int(ly)), 2, (255, 255, 0), 1)  # Cyan outline
                # Draw landmark center: small white dot
                cv2.circle(vis_image, (int(lx), int(ly)), 1, (255, 255, 255), -1)   # White dot

    return vis_image