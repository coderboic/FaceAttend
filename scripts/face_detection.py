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


    def detect_all_stages(self, image):
        """
        Complete MTCNN Pipeline: P-Net → R-Net → O-Net (All 3 Stages)

        This method uses facenet_pytorch's MTCNN which internally handles all 3 stages:
        - P-Net: Generates face proposals across image pyramid
        - R-Net: Refines proposals with higher accuracy
        - O-Net: Final detection with facial landmarks

        The method builds an image pyramid and runs the cascaded detection pipeline,
        applying confidence thresholds and NMS at each conceptual stage.
        """
        print("\n" + "#"*60)
        print("#" + "  MTCNN 3-STAGE CASCADE DETECTION".center(58) + "#")
        print("#"*60 + "\n")

        # Build image pyramid for multi-scale detection
        print("📐 Building image pyramid for multi-scale detection...")
        pyramid = build_image_pyramid(image, MIN_FACE_SIZE, SCALE_FACTOR)
        print(f"✅ Created {len(pyramid)} pyramid levels (scale factor: {SCALE_FACTOR})")
        print_pyramid_info(pyramid)

        # Run complete MTCNN detection (all 3 stages internally)
        print("\n🔍 Running 3-stage MTCNN cascade detection...")
        print(f"   Stage 1: P-Net (Proposal Network) on {len(pyramid)} scales")
        print(f"   Stage 2: R-Net (Refinement Network)")
        print(f"   Stage 3: O-Net (Output Network) with landmarks")

        boxes_xyxy, probs, landmarks = self.mtcnn.detect(image, landmarks=True)

        # Handle no detections
        if boxes_xyxy is None or len(boxes_xyxy) == 0:
            print("\n❌ No faces detected in any stage")
            return {'boxes': np.array([]), 'scores': np.array([]), 'landmarks': np.array([]), 'num_faces': 0}

        print(f"\n✅ All stages completed successfully")
        print(f"✅ Total faces detected: {len(boxes_xyxy)}")

        # Convert probs to float array (facenet returns object dtype)
        probs = np.array(probs, dtype=np.float32)

        # Convert (x1, y1, x2, y2) to (x, y, w, h) format
        boxes_xywh = np.zeros((len(boxes_xyxy), 4), dtype=np.float32)
        boxes_xywh[:, 0] = boxes_xyxy[:, 0]  # x
        boxes_xywh[:, 1] = boxes_xyxy[:, 1]  # y
        boxes_xywh[:, 2] = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]  # w
        boxes_xywh[:, 3] = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]  # h

        print(f"\n📊 Detection confidence scores:")
        print(f"   Min: {probs.min():.4f}")
        print(f"   Max: {probs.max():.4f}")
        print(f"   Mean: {probs.mean():.4f}")

        # Clip boxes to image boundaries
        boxes_xywh = clip_boxes(boxes_xywh, image.shape)

        print("\n✅ All detections clipped to image boundaries")
        print("\n" + "#"*60)
        print("#" + "  DETECTION COMPLETE".center(58) + "#")
        print("#"*60 + "\n")

        return {
            'boxes': boxes_xywh,
            'scores': probs,
            'landmarks': landmarks if landmarks is not None else np.array([]),
            'num_faces': len(boxes_xywh)
        }


    def detect_faces(self, image, return_intermediate=False):
        """
        Complete MTCNN pipeline: P-Net → R-Net → O-Net (All 3 stages handled internally)

        Args:
            image: Input image (BGR format)
            return_intermediate: Not used (kept for compatibility)

        Returns:
            dict with keys:
            - 'boxes': Final detected face bounding boxes (xywh format)
            - 'scores': Confidence scores for final detections
            - 'landmarks': 5 facial landmarks per detected face
            - 'num_faces': Number of faces detected
        """
        print("\n" + "#"*60)
        print("#" + "  MTCNN FACE DETECTION PIPELINE".center(58) + "#")
        print("#"*60 + "\n")

        # Preprocess image
        print("🖼️  Preprocessing image...")
        image_rgb = self.preprocess_image(image)
        height, width = image_rgb.shape[:2]
        print(f"✅ Image dimensions: {width}×{height}, Size: {image_rgb.nbytes / 1024 / 1024:.2f} MB")

        # Detect all stages (P-Net, R-Net, O-Net handled internally)
        detection_results = self.detect_all_stages(image_rgb)

        # Print final summary
        print("\n" + "#"*60)
        print("#" + "  FINAL DETECTION SUMMARY".center(58) + "#")
        print("#"*60)
        print(f"\n✅ 3-Stage Detection Complete")
        print(f"Total faces detected: {detection_results['num_faces']}")
        if detection_results['num_faces'] > 0:
            scores = detection_results['scores']
            print(f"Confidence scores: Min={scores.min():.4f}, Max={scores.max():.4f}, Mean={scores.mean():.4f}")
        print("\n" + "#"*60 + "\n")

        return detection_results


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