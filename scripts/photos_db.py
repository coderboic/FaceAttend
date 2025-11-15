import os
from PIL import Image
def populate_database_from_folder(folder_path,db):
  """
   Load student photos from folder and register them

    Folder structure:
    students_photos/
    ├── student1/
    │   ├── photo1.jpg
    │   └── photo2.jpg
    ├── student2/
    │   └── photo1.jpg
    ...
    """

    for student_folder in os.listdir(folder_path):
        student_path = os.path.join(folder_path, student_folder)

        if not os.path.isdir(student_path):
            continue

        # Get first photo as representative
        photos = [f for f in os.listdir(student_path) if f.endswith(('.jpg', '.png'))]

        if photos:
            photo_path = os.path.join(student_path, photos[0])
            face_image = cv2.imread(photo_path)
            # Extract student info from folder name
            student_info = student_folder.split('_')
            name = student_info[0]
            roll_number = student_folder[1]

            # Register
            db.register_student(
                name=name,
                roll_number=roll_number,
                face_image=face_image,
                email=f"{roll_number}@college.edu"
            )
