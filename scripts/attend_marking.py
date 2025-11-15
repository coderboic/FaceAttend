from datetime import datetime ,date
import sqlite3
from scripts.face_embedding_database import StudentDatabase
class AttendanceMarker:
  def __init__(self, db_path='attendance.db'):
    self.db = StudentDatabase(db_path)

  def mark_attendance(self, student_id, confidence=1.0):
    """
    Mark student as present

    Args:
        student_id: Student ID
        confidence: Recognition confidence (0-1)
    """

    conn = sqlite3.connect(self.db.db_path)
    cursor = conn.cursor()

    today = date.today()
    current_time = datetime.now().time()

    try:
        cursor.execute('''
            INSERT INTO attendance (student_id, date, time, confidence)
            VALUES (?, ?, ?, ?)
        ''', (student_id, today, str(current_time), confidence))
        conn.commit()
        print(f"✅ Marked attendance for student_id: {student_id}")

    except Exception as e:
      print(f"❌ Error marking attendance: {e}")

    conn.close()
  def mark_attendance_from_matches(self, matches):
    """
    Mark attendance for all recognized students

    Args:
        matches: List of recognized face matches
    """

    marked_students = []

    for match in matches:
        if match['matched'] and match['similarity'] >= 0.6:
            self.mark_attendance(
                student_id=match['student_id'],
                confidence=match['similarity']
            )
            marked_students.append({
                'name': match['name'],
                'similarity': match['similarity']
            })

    return marked_students
  def get_today_attendance(self):
    """Get today's attendance report"""

    conn = sqlite3.connect(self.db.db_path)
    conn.row_factory = sqlite3.Row  # Return results as dictionaries
    cursor = conn.cursor()

    today = date.today()

    cursor.execute('''
        SELECT s.name, s.roll_number, a.time, CAST(a.confidence AS REAL) as confidence
        FROM attendance a
        JOIN students s ON a.student_id = s.student_id
        WHERE a.date = ?
        ORDER BY a.time
    ''', (today,))

    rows = cursor.fetchall()
    conn.close()

    # Convert rows to tuples with proper types
    records = []
    for row in rows:
      records.append((
        row['name'],
        row['roll_number'],
        row['time'],
        float(row['confidence']) if row['confidence'] is not None else 0.0
      ))

    return records

  def generate_report(self):
    """ Generate attendance report """
    records=self.get_today_attendance()

    print("\n" + "="*60)
    print("Attendance Report - " + str(date.today()))
    print("\n" + "="*60)

    for name,roll_number,time,confidence in records:
      print(f"{name:20} | {roll_number:10} | {time:8} | {confidence:.4f}")

    print("="*60)
    print(f"Total Present: {len(records)}")