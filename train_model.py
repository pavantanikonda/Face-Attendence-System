import sys
import os
sys.path.append(r"C:\Users\pavan\AppData\Local\Python\pythoncore-3.14-64\Lib\site-packages")

import face_recognition
import os
import pickle

dataset_path = "dataset"
encodings = []
names = []

for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        image = face_recognition.load_image_file(img_path)
        face_enc = face_recognition.face_encodings(image)

        if face_enc:
            encodings.append(face_enc[0])
            names.append(person)

data = {"encodings": encodings, "names": names}

with open("trainer/model.pkl", "wb") as f:
    pickle.dump(data, f)

print("Model trained successfully!")