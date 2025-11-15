# Bounding box utility functions for MTCNN

import numpy as np

def apply_bbox_regression(boxes, offsets):
    """Apply bounding box regression: x'=x+tx*w, y'=y+ty*h, w'=w*exp(tw), h'=h*exp(th)"""
    refined_boxes = boxes.copy()
    x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    tx, ty, tw, th = offsets[:, 0], offsets[:, 1], offsets[:, 2], offsets[:, 3]
    
    refined_boxes[:, 0] = x + tx * w
    refined_boxes[:, 1] = y + ty * h
    refined_boxes[:, 2] = w * np.exp(tw)  # exp ensures positive width
    refined_boxes[:, 3] = h * np.exp(th)  # exp ensures positive height
    
    return refined_boxes


def xywh_to_xyxy(boxes):
    """Convert boxes from (x, y, w, h) to (x1, y1, x2, y2) format"""
    xyxy_boxes = np.zeros_like(boxes)
    xyxy_boxes[:, 0] = boxes[:, 0]  # x1 = x
    xyxy_boxes[:, 1] = boxes[:, 1]  # y1 = y
    xyxy_boxes[:, 2] = boxes[:, 0] + boxes[:, 2]  # x2 = x + w
    xyxy_boxes[:, 3] = boxes[:, 1] + boxes[:, 3]  # y2 = y + h
    return xyxy_boxes


def calculate_iou(box1, box2):
    """Calculate Intersection over Union: IoU = intersection_area / union_area"""
    # Find intersection rectangle
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    
    # Calculate intersection area
    inter_width = max(0, x2_inter - x1_inter)
    inter_height = max(0, y2_inter - y1_inter)
    inter_area = inter_width * inter_height
    
    if inter_area == 0:
        return 0.0
    
    # Calculate union area
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area
    
    return inter_area / union_area


def calculate_iou_batch(boxes, target_box):
    """Vectorized IoU calculation between multiple boxes and one target box"""
    # Find intersections (vectorized)
    x1_inter = np.maximum(boxes[:, 0], target_box[0])
    y1_inter = np.maximum(boxes[:, 1], target_box[1])
    x2_inter = np.minimum(boxes[:, 2], target_box[2])
    y2_inter = np.minimum(boxes[:, 3], target_box[3])
    
    # Calculate intersection areas
    inter_widths = np.maximum(0, x2_inter - x1_inter)
    inter_heights = np.maximum(0, y2_inter - y1_inter)
    inter_areas = inter_widths * inter_heights
    
    # Calculate union areas
    box_areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    target_area = (target_box[2] - target_box[0]) * (target_box[3] - target_box[1])
    union_areas = box_areas + target_area - inter_areas
    
    return inter_areas / (union_areas + 1e-7)


def nms(boxes, scores, iou_threshold):
    """Non-Maximum Suppression: remove overlapping boxes, keep highest confidence"""
    if len(boxes) == 0:
        return []
    
    # Convert to (x1, y1, x2, y2) format
    xyxy_boxes = xywh_to_xyxy(boxes)
    
    # Sort by score descending
    sorted_indices = np.argsort(scores)[::-1]
    keep = []
    
    while len(sorted_indices) > 0:
        # Keep highest scoring box
        current_idx = sorted_indices[0]
        keep.append(current_idx)
        
        if len(sorted_indices) == 1:
            break
        
        # Calculate IoU with remaining boxes
        current_box = xyxy_boxes[current_idx]
        remaining_boxes = xyxy_boxes[sorted_indices[1:]]
        ious = calculate_iou_batch(remaining_boxes, current_box)
        
        # Keep boxes with IoU below threshold
        keep_mask = ious <= iou_threshold
        keep_indices = np.where(keep_mask)[0]
        sorted_indices = sorted_indices[keep_indices + 1]
    
    return keep


def clip_boxes(boxes, image_shape):
    """Clip boxes to image boundaries"""
    height, width = image_shape[:2]
    clipped = boxes.copy()
    
    clipped[:, 0] = np.clip(boxes[:, 0], 0, width - 1)  # x
    clipped[:, 1] = np.clip(boxes[:, 1], 0, height - 1)  # y
    clipped[:, 2] = np.minimum(boxes[:, 2], width - clipped[:, 0])  # w
    clipped[:, 3] = np.minimum(boxes[:, 3], height - clipped[:, 1])  # h
    
    return clipped
