#!/usr/bin/env python3
"""
Register students from photos in student_photos/ folder
Run this script to extract face embeddings and store them in the database
"""

import os
import sys
import cv2
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scripts.face_embedding_database import StudentDatabase, FaceEmbeddingExtractor
from scripts.face_detection import MTCNNDetector


def register_students_from_folder(folder_path='student_photos'):
    """
    Register all students from photos in the student_photos/ folder

    Args:
        folder_path: Path to folder containing student photos

    Returns:
        bool: True if at least one student was registered
    """

    print("\n" + "="*70)
    print("STUDENT REGISTRATION SYSTEM")
    print("="*70)

    # Check if folder exists
    if not os.path.exists(folder_path):
        print(f"\n❌ Folder not found: {folder_path}")
        print(f"\nCreate it with: mkdir -p {folder_path}")
        print(f"Then add student photos to that folder")
        return False

    # Initialize database and face detector
    db = StudentDatabase('attendance.db')
    detector = MTCNNDetector(device='cpu')
    embedding_extractor = FaceEmbeddingExtractor()

    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []

    for ext in image_extensions:
        image_files.extend(Path(folder_path).glob(f'*{ext}'))
        image_files.extend(Path(folder_path).glob(f'*{ext.upper()}'))

    if not image_files:
        print(f"\n❌ No image files found in {folder_path}/")
        print(f"\nSupported formats: jpg, jpeg, png, bmp")
        return False

    print(f"\n📷 Found {len(image_files)} student photo(s)")
    print("="*70)

    registered = 0
    failed = 0

    for idx, image_path in enumerate(sorted(image_files), 1):
        filename = image_path.name

        # Extract student info from filename
        # Expected format: A001_name.jpg or student_001.jpg or any_name.jpg
        name_part = image_path.stem  # filename without extension

        # Try to parse roll_number and name
        if '_' in name_part:
            parts = name_part.split('_', 1)
            roll_number = parts[0]
            student_name = parts[1].replace('_', ' ')
        else:
            roll_number = f"STU{idx:03d}"
            student_name = name_part.replace('_', ' ')

        print(f"\n[{idx}/{len(image_files)}] Registering student...")
        print(f"  Name:        {student_name}")
        print(f"  Roll Number: {roll_number}")
        print(f"  File:        {filename}")

        try:
            # Load image
            image = cv2.imread(str(image_path))

            if image is None:
                print(f"  ❌ Failed to load image")
                failed += 1
                continue

            print(f"  📸 Image loaded: {image.shape[1]}x{image.shape[0]} pixels")

            # Detect face in the image
            detections = detector.detect_faces(image)

            if detections['num_faces'] == 0:
                print(f"  ❌ No face detected in image")
                failed += 1
                continue

            if detections['num_faces'] > 1:
                print(f"  ⚠️  Found {detections['num_faces']} faces, using the first one")

            # Extract the first detected face
            x, y, w_face, h_face = detections['boxes'][0]
            x, y, w_face, h_face = int(x), int(y), int(w_face), int(h_face)

            # Add padding same as in group photo processing (10 pixels)
            padding = 10
            h, w = image.shape[:2]
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(w, x + w_face + padding)
            y2 = min(h, y + h_face + padding)

            # Crop face patch
            face_patch = image[y1:y2, x1:x2]

            if face_patch.shape[0] < 30 or face_patch.shape[1] < 30:
                print(f"  ❌ Detected face too small: {face_patch.shape[1]}x{face_patch.shape[0]} pixels")
                failed += 1
                continue

            print(f"  🔍 Face detected: {detections['boxes'][0].astype(int)} (confidence: {detections['scores'][0]:.4f})")
            print(f"  ✂️  Cropped face: {face_patch.shape[1]}x{face_patch.shape[0]} pixels")

            # Extract embedding from cropped face
            embedding = embedding_extractor.extract_embedding(face_patch)
            print(f"  🧠 Embedding extracted: 128-D vector")

            # Register student with embedding
            conn = __import__('sqlite3').connect(db.db_path)
            cursor = conn.cursor()
            try:
                cursor.execute('''
                    INSERT INTO students (name, roll_number, email, phone, face_embedding)
                    VALUES (?, ?, ?, ?, ?)
                ''', (
                    student_name,
                    roll_number,
                    f"{student_name.lower().replace(' ', '.')}@college.edu",
                    None,
                    embedding.tobytes()
                ))
                conn.commit()
                registered += 1
                print(f"  ✅ Registered successfully")
            except __import__('sqlite3').IntegrityError:
                print(f"  ⚠️ Student already exists: {student_name}")
            finally:
                conn.close()

        except Exception as e:
            print(f"  ❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "="*70)
    print("REGISTRATION COMPLETE!")
    print("="*70)
    print(f"✅ Successfully registered: {registered} student(s)")
    if failed > 0:
        print(f"❌ Failed: {failed} student(s)")

    if registered > 0:
        print("\n🎉 Students registered in database!")
        print("\nNext steps:")
        print("  1. Place group photo in: group_photos/ or root directory")
        print("  2. Run: python3 -m scripts.workflow")
        print("\nThe system will:")
        print("  • Detect all faces in the group photo")
        print("  • Match them with registered students")
        print("  • Mark attendance and generate a report")
        return True
    else:
        print("\n⚠️  No students were registered!")
        print("Make sure:")
        print("  • Photo files are in 'student_photos/' folder")
        print("  • Files are valid image format (jpg, jpeg, png, bmp)")
        print("  • Faces are clearly visible in photos")
        return False


def main():
    """Main registration function"""

    try:
        success = register_students_from_folder('student_photos')
        return 0 if success else 1

    except Exception as e:
        print(f"\n❌ Fatal error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
