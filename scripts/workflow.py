from scripts.face_embedding_database import StudentDatabase
from scripts.group_detect_extrac import GroupPhotoProcessor
from scripts.Face_matching import FaceRecognizer, visualize_recognition_results
from scripts.attend_marking import AttendanceMarker
import cv2
class SmartAttendanceSystem:
  """Complete attendance system workflow"""

  def __init__(self, db_path='attendance.db'):
    self.db = StudentDatabase(db_path)
    self.processor = GroupPhotoProcessor()
    self.recognizer = FaceRecognizer(db_path)
    self.marker = AttendanceMarker(db_path)

  def process_group_photo(self, group_image_path):
    """
    Complete workflow: detect → recognize → mark attendance

    Args:
        group_image_path: Path to group photo

    Returns:
        results: Attendance marking results
                """

    print("\n" + "="*60)
    print("SMART ATTENDANCE SYSTEM")
    print("="*60)

    # Step 1: Extract faces from group photo
    print("\n📷 STEP 1: Detecting faces in group photo...")
    faces_list = self.processor.detect_and_extract_faces(group_image_path)

    # Step 2: Recognize faces
    print("\n🔍 STEP 2: Recognizing faces...")
    matches = self.recognizer.recognize_multiple_faces(faces_list)

    # Step 3: Mark attendance
    print("\n✍️  STEP 3: Marking attendance...")
    marked_students = self.marker.mark_attendance_from_matches(matches)

    # Step 4: Visualize results
    print("\n📊 STEP 4: Generating visualization...")
    visualize_recognition_results(group_image_path, matches)

    # Step 5: Generate report
    print("\n📋 STEP 5: Generating report...")
    self.marker.generate_report()

    return {
        'total_faces_detected': len(faces_list),
        'total_recognized': len([m for m in matches if m['matched']]),
        'total_unknown': len([m for m in matches if not m['matched']]),
        'marked_students': marked_students,
        'matches': matches
    }
if __name__ == '__main__':

    # Initialize system
    system = SmartAttendanceSystem('attendance.db')

    # Process group photo
    results = system.process_group_photo('group_test_1.png')

    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"✅ Faces detected: {results['total_faces_detected']}")
    print(f"✅ Students recognized: {results['total_recognized']}")
    print(f"⚠️  Unknown faces: {results['total_unknown']}")