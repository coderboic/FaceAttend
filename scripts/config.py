# MTCNN Configuration - Parameters for 3-stage face detection

# ⚠️ LIMITATION: P-NET THRESHOLD
# facenet_pytorch's MTCNN has internal P-Net filtering that cannot be controlled.
# The 'pnet' threshold value below is NOT actively used by the library.
# facenet_pytorch returns only high-confidence proposals (minimum confidence ~0.9990).
# This is acceptable for attendance systems but doesn't represent true MTCNN cascade.
# For full threshold control, use pure PyTorch MTCNN library instead.

# Image pyramid parameters
SCALE_FACTOR = 0.709  # Ratio between consecutive pyramid levels (standard MTCNN value)
MIN_FACE_SIZE = 20  # Minimum face size to detect in pixels
MIN_CONFIDENCE = 0.9  # Final confidence threshold (90%+)
IOU_THRESHOLD = 0.5  # IoU threshold for NMS

# Network input sizes (fixed by architecture)
P_NET_SIZE = 12  # P-Net processes 12×12 patches
R_NET_SIZE = 24  # R-Net processes 24×24 crops
O_NET_SIZE = 48  # O-Net processes 48×48 crops

# Stage-specific confidence thresholds
STAGE_THRESHOLDS = {
    'pnet': 0.5,  # P-Net: loose threshold for many candidates
    'rnet': 0.7,  # R-Net: moderate filtering
    'onet': 0.9   # O-Net: strict final detection
}

# NMS thresholds for each stage
NMS_THRESHOLDS = {
    'pnet': 0.5,  # After P-Net proposals
    'rnet': 0.6,  # After R-Net refinement
    'onet': 0.5   # After O-Net final detection
}

# Facial landmark names (5 points detected by O-Net)
LANDMARK_NAMES = ['left_eye', 'right_eye', 'nose', 'left_mouth_corner', 'right_mouth_corner']
