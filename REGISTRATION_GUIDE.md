# 📚 STUDENT REGISTRATION GUIDE

## Step 1: Prepare Photos

Place your student photos in the `student_photos/` folder:

```
student_photos/
├── A001_rahul.jpg        (recommended: roll_number_name.jpg)
├── A002_priya.jpg
├── A003_amit.jpg
└── ... or any format:
    ├── student_001.jpg
    ├── john_doe.jpg
    └── etc.
```

## Step 2: Run Registration Script

```bash
# Navigate to project root
cd /home/rishabh/Desktop/projects/attendance_system_Self

# Activate virtual environment
source venv/bin/activate

# Run registration
python3 register_students.py
```

## What It Does

The script will:
1. 📷 Find all photos in `student_photos/` folder
2. 🔍 Detect faces using MTCNN
3. 🧠 Extract face embeddings using FaceNet (128-dimensional vectors)
4. 💾 Store embeddings in SQLite database (`attendance.db`)
5. ✅ Print confirmation for each student

## Expected Output

```
======================================================================
STUDENT REGISTRATION SYSTEM
======================================================================

📷 Found 3 student photo(s)
======================================================================

[1/3] Registering student...
  Name:        Rahul Kumar
  Roll Number: A001
  File:        A001_rahul.jpg
  📸 Image loaded: 480x640 pixels
  ✅ Registered successfully

[2/3] Registering student...
  Name:        Priya Sharma
  Roll Number: A002
  File:        A002_priya.jpg
  📸 Image loaded: 480x640 pixels
  ✅ Registered successfully

[3/3] Registering student...
  Name:        Amit Patel
  Roll Number: A003
  File:        A003_amit.jpg
  📸 Image loaded: 480x640 pixels
  ✅ Registered successfully

======================================================================
REGISTRATION COMPLETE!
======================================================================
✅ Successfully registered: 3 student(s)

🎉 Students registered in database!

Next steps:
  1. Place group photo in: group_photos/ or root directory
  2. Run: python3 -m scripts.workflow

The system will:
  • Detect all faces in the group photo
  • Match them with registered students
  • Mark attendance and generate a report
```

## Photo Naming Conventions (Optional)

The script is flexible with naming:

### **Recommended Format:**
```
A001_rahul.jpg          (roll_number_name.jpg)
A002_priya_sharma.jpg   (roll_number_firstname_lastname.jpg)
```

### **Other Formats (also work):**
```
student_001.jpg         → Name: "student", Roll: "STU001"
john_doe.jpg            → Name: "john doe", Roll: "STU001"
001.jpg                 → Name: "001", Roll: "STU001"
```

## What Gets Stored in Database

For each registered student:

```
┌────────────┬──────────────┬──────────────┬────────────────────┐
│ student_id │ name         │ roll_number  │ face_embedding     │
├────────────┼──────────────┼──────────────┼────────────────────┤
│ 1          │ Rahul Kumar  │ A001         │ [0.12, 0.45, ...] │
│ 2          │ Priya Sharma │ A002         │ [0.34, 0.56, ...] │
│ 3          │ Amit Patel   │ A003         │ [0.78, 0.90, ...] │
└────────────┴──────────────┴──────────────┴────────────────────┘
```

The `face_embedding` is a 128-dimensional vector that uniquely identifies the face.

## Then: Mark Attendance

Once students are registered:

```bash
# Place a group photo containing these students
# File: group_test_1.png or group_photos/group_photo.jpg

# Run workflow to mark attendance
python3 -m scripts.workflow
```

This will:
1. ✅ Detect all faces in group photo
2. ✅ Compare with registered student embeddings
3. ✅ Find the best match for each face
4. ✅ Mark matched students as present
5. ✅ Generate report and visualization

## Troubleshooting

### Issue: "No image files found"
- **Check:** Photos are in `student_photos/` folder?
- **Check:** Photos are valid format? (jpg, jpeg, png, bmp)
- **Fix:** `ls -la student_photos/`

### Issue: "Failed to load image"
- **Check:** Image file is corrupted?
- **Check:** Image format is supported?
- **Fix:** Try opening the image manually with an image viewer

### Issue: "No faces detected"
- **Check:** Faces are clearly visible in photos?
- **Check:** Photo quality is good?
- **Check:** Faces are not too small or at weird angles?
- **Fix:** Use clear, front-facing portrait photos

### Issue: "Face embedding extraction failed"
- **Check:** PyTorch/FaceNet is installed?
- **Fix:** `pip install facenet-pytorch`

## Database File

After registration, you'll have:
```
attendance.db           ← SQLite database with student faces
```

This file contains:
- Student names, roll numbers, emails
- Face embeddings (128-D vectors)
- Attendance records (added when marking attendance)

## Start Over?

To re-register students (clear old database):

```bash
rm attendance.db
python3 register_students.py
```

---

**Ready? Run it now! 🚀**

```bash
source venv/bin/activate
python3 register_students.py
```
