import torch
import cv2
import numpy as np
from facenet_pytorch import InceptionResnetV1
import sqlite3
from datetime import datetime
class FaceEmbeddingExtractor:
    def __init__(self, device='cpu'):
        """Initialize FaceNet model"""

        # Load pre-trained InceptionResNetV1 model
        self.model = InceptionResnetV1(pretrained='vggface2').eval()
        self.model = self.model.to(device)
        self.device = device

        print("✅ FaceNet model loaded successfully")
    def extract_embedding(self, face_image):
      """
      Extract 128-dimensional embedding from face image

      Args:
          face_image: Face patch (BGR, numpy array or torch tensor)

      Returns:
          embedding: 128-dim vector representing the face
          """

      # Convert to tensor if numpy
      if isinstance(face_image, np.ndarray):
          # Resize to 160x160 (FaceNet requirement)
          face_image = cv2.resize(face_image, (160, 160))

          # Convert BGR to RGB
          face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)

          # Convert to tensor
          face_tensor = torch.FloatTensor(face_image).permute(2, 0, 1).unsqueeze(0)
      else:
          face_tensor = face_image

      # Normalize (ImageNet normalization)
      face_tensor = face_tensor / 255.0
      face_tensor = (face_tensor - 0.5) / 0.5

      # Extract embedding
      with torch.no_grad():
          embedding = self.model(face_tensor.to(self.device))

      # Convert to numpy
      embedding = embedding.cpu().numpy()[0]

      return embedding
class StudentDatabase:
    def __init__(self,db_path='attendance.db'):
        self.db_path=db_path
        self.init_database()

    def init_database(self):
      """Create database schema"""

      conn = sqlite3.connect(self.db_path)
      cursor = conn.cursor()

      # Students table
      cursor.execute('''
          CREATE TABLE IF NOT EXISTS students (
              student_id INTEGER PRIMARY KEY,
              name TEXT UNIQUE NOT NULL,
              roll_number TEXT UNIQUE,
              email TEXT,
              phone TEXT,
              face_embedding BLOB NOT NULL,
              registration_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
          )
      ''')
              # Attendance table
      cursor.execute('''
          CREATE TABLE IF NOT EXISTS attendance (
              attendance_id INTEGER PRIMARY KEY,
              student_id INTEGER NOT NULL,
              date DATE NOT NULL,
              time TIME NOT NULL,
              confidence REAL,
              FOREIGN KEY(student_id) REFERENCES students(student_id)
          )
      ''')

      conn.commit()
      conn.close()

      print("✅ Database initialized")

    def register_student(self, name, roll_number, face_image, email=None, phone=None):
      """
      Register new student with face embedding

      Args:
          name: Student name
          roll_number: Student ID/roll number
          face_image: Face image (numpy array)
          email: Email address
          phone: Phone number
      """

      # Extract embedding
      extractor = FaceEmbeddingExtractor()
      embedding = extractor.extract_embedding(face_image)

      # Store in database
      conn=sqlite3.connect(self.db_path)
      cursor = conn.cursor()
      try:
          cursor.execute('''
              INSERT INTO students (name, roll_number, email, phone, face_embedding)
              VALUES (?, ?, ?, ?, ?)
          ''', (name, roll_number, email, phone, embedding.tobytes()))

          conn.commit()
          print(f"✅ Registered: {name} ({roll_number})")

      except sqlite3.IntegrityError:
          print(f"⚠️ Student already exists: {name}")

      conn.close()
    def get_all_embeddings(self):
      """Get all student embeddings from database"""

      conn = sqlite3.connect(self.db_path)
      cursor = conn.cursor()

      cursor.execute('SELECT student_id, name, face_embedding FROM students')
      rows = cursor.fetchall()

      embeddings_dict = {}
      for student_id, name, embedding_blob in rows:
          embedding = np.frombuffer(embedding_blob, dtype=np.float32)
          embeddings_dict[student_id] = {
              'name': name,
              'embedding': embedding
          }

      conn.close()
      return embeddings_dict