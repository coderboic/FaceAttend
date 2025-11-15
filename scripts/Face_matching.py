from scipy.spatial.distance import euclidean , cosine
from scripts.face_embedding_database import StudentDatabase
import cv2
import numpy as np
class FaceRecognizer:
  """Match detected faces with database students"""
  def __init__(self, db_path='attendance.db', similarity_threshold=0.6):
      """
      Initialize recognizer

      Args:
          similarity_threshold: Minimum similarity to consider as match (0-1)
              - 0.6: Strict matching (high accuracy, fewer false positives)
              - 0.5: Balanced
              - 0.4: Loose matching (more detections, more false positives)
      """

      self.db = StudentDatabase(db_path)
      self.similarity_threshold = similarity_threshold
  def calculate_similarity(self, embedding1, embedding2):
      """
      Calculate cosine similarity between two embeddings

      Returns:
          similarity: Score from 0 to 1 (1 = identical, 0 = completely different)
      """

      # Normalize embeddings
      embedding1 = embedding1 / np.linalg.norm(embedding1)
      embedding2 = embedding2 / np.linalg.norm(embedding2)

      # Cosine similarity
      similarity = np.dot(embedding1, embedding2)

      return similarity
  def recognize_face(self, face_embedding):
    """
    Match face with database students

    Args:
        face_embedding: 128-dim face embedding

    Returns:
        match: {
            'student_id': int,
            'name': str,
            'similarity': float,
            'matched': bool
        }
    """

    # Get all database embeddings
    db_embeddings = self.db.get_all_embeddings()

    best_match = None
    best_similarity = 0

    # Compare with all students
    for student_id, student_data in db_embeddings.items():
        similarity = self.calculate_similarity(
            face_embedding,
            student_data['embedding']
        )

        # Debug: Print similarity scores
        print(f"  Comparing with {student_data['name']}: {similarity:.4f} (threshold: {self.similarity_threshold})")

        if similarity > best_similarity:
            best_similarity = similarity
            best_match = {
                'student_id': student_id,
                'name': student_data['name'],
                'similarity': similarity,
                'matched': similarity >= self.similarity_threshold
            }

    if best_match is None:
        best_match = {
            'student_id': None,
            'name': 'Unknown',
            'similarity': 0,
            'matched': False
        }

    return best_match
  def recognize_multiple_faces(self, faces_list):
    """
    Recognize multiple faces from group photo

    Args:
        faces_list: List of face dictionaries with embeddings

    Returns:
        matches: List of recognized students
    """

    matches = []

    for face in faces_list:
        match = self.recognize_face(face['embedding'])
        match['face_patch'] = face['face_patch']
        match['bbox'] = face['bbox']
        match['confidence'] = match['similarity']  # Use similarity as confidence for matching

        matches.append(match)

    return matches


def visualize_recognition_results(image_path, matches, output_path='recognition_results.jpg'):
    """
    Visualize recognized faces with student names and confidence scores
    """

    image = cv2.imread(image_path)
    result = image.copy()

    for match in matches:
        x1, y1, x2, y2 = match['bbox']

        # Color: Green if matched, Red if unknown
        color = (0, 255, 0) if match['matched'] else (0, 0, 255)

        # Draw bounding box
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

        # Draw label
        label = f"{match['name']} ({match['similarity']:.2f})"

        cv2.putText(
            result,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    cv2.imwrite(output_path, result)
    print(f"✅ Results saved: {output_path}")

    return result