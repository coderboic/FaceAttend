from scripts.face_detection import MTCNNDetector
import cv2
from scripts.face_embedding_database import FaceEmbeddingExtractor
class GroupPhotoProcessor:
  """Process group photos and extract individual faces"""
  def __init__(self):
      """Initialize face detector"""
      self.detector = MTCNNDetector(device='cpu')
      self.embedding_extractor = FaceEmbeddingExtractor()

  def detect_and_extract_faces(self, group_image_path):
      """
      Detect all faces in group photo and extract face patches

      Args:
          group_image_path: Path to group photo

      Returns:
          faces_list: List of face patches and their coordinates
      """

      # Load image
      image = cv2.imread(group_image_path)
      h, w = image.shape[:2]

      print(f"📷 Processing image: {group_image_path} ({w}x{h})")

      # Detect faces using MTCNN
      detections = self.detector.detect_faces(image)

      print(f"✅ Detected {detections['num_faces']} faces")

      faces_list = []
      boxes=detections['boxes']
      scores=detections['scores']
      for i in range(detections['num_faces']):
        x, y, w_face, h_face = boxes[i]
        confidence = scores[i]

        # Convert to integers (MTCNN returns floats)
        x, y, w_face, h_face = int(x), int(y), int(w_face), int(h_face)

        # Extract face patch with padding
        padding = 10
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(w, x + w_face + padding)
        y2 = min(h, y + h_face + padding)

        face_patch = image[y1:y2, x1:x2]
        if face_patch.shape[0] < 30 or face_patch.shape[1] < 30:
          continue
        embedding = self.embedding_extractor.extract_embedding(face_patch)
        faces_list.append({
          'face_patch': face_patch,
          'embedding': embedding,
          'bbox': (x1, y1, x2, y2),
          'confidence': confidence,
          'index': i
        })
      print(f"Extracted {len(faces_list)} face embeddings")

      return faces_list
