import subprocess
from flask import Flask, render_template, request, redirect, url_for, send_file
import io
import cv2
import face_recognition
import pickle
import pandas as pd
import os
import shutil
from datetime import datetime

app = Flask(__name__)
print("Server is starting... Loading AI Model now.")

# Load trained model
try:
    with open("trainer/model.pkl", "rb") as f:
        data = pickle.load(f)
except FileNotFoundError:
    print("Error: model.pkl not found. Please register staff first.")
    data = {"encodings": [], "names": []}

# --- ROUTES ---

@app.route("/")
@app.route("/attendance")
def index():
    file = "attendance.csv"
    today = datetime.now().strftime("%Y-%m-%d")
    total_staff = 60  
    attendance_list = []
    present_val = 0

    try:
        df = pd.read_csv(file)
        attendance_list = df.to_dict(orient='records')
        present_val = len(df[df['Date'] == today])
    except:
        pass

    absent_val = total_staff - present_val
    return render_template("attendance.html", 
                           attendance=attendance_list,
                           total_staff=total_staff, 
                           present_today=present_val, 
                           absent_today=absent_val)

@app.route("/mark")
def mark():
    # This links your 'Mark Attendance' button to the camera function
    return start_attendance()

def start_attendance():
    cam = cv2.VideoCapture(0)
    while True:
        ret, frame = cam.read()
        if not ret: break
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, faces)

        for enc, face_loc in zip(encodings, faces):
            # FIXED: Tolerance set to 0.45 to stop misidentifying Pavan as Abhishek
            matches = face_recognition.compare_faces(data["encodings"], enc, tolerance=0.45)
            name = "Unknown"

            if True in matches:
                match_index = matches.index(True)
                name = data["names"][match_index]
                mark_attendance(name)

            # Draw UI on Camera Feed
            top, right, bottom, left = face_loc
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, f"Staff: {name}", (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Attendance System", frame)
        if cv2.waitKey(1) == 27: # ESC to close
            break

    cam.release()
    cv2.destroyAllWindows()
    return redirect(url_for('index'))

def mark_attendance(name):
    file = "attendance.csv"
    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")

    if not os.path.exists(file):
        df = pd.DataFrame(columns=["Name", "Date", "Check-In", "Check-Out", "Total Hours", "Status"])
        df.to_csv(file, index=False)

    df = pd.read_csv(file)
    mask = (df['Name'] == name) & (df['Date'] == today)

    if mask.any():
        # Update Check-Out
        df.loc[mask, 'Check-Out'] = current_time
        df.loc[mask, 'Status'] = "Checked Out"
        # Calculate hours logic...
        try:
            t1 = datetime.strptime(df.loc[mask, 'Check-In'].values[0], '%H:%M:%S')
            t2 = datetime.strptime(current_time, '%H:%M:%S')
            duration = t2 - t1
            df.loc[mask, 'Total Hours'] = str(duration).split('.')[0]
        except: pass
    else:
        # First Check-In
        new_row = {"Name": name, "Date": today, "Check-In": current_time, "Check-Out": "--", "Total Hours": "--", "Status": "Present"}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    df.to_csv(file, index=False)

@app.route('/register')
def register():
    return render_template('register.html')

@app.route('/register_face', methods=['POST'])
def register_face():
    name = request.form.get('staff_name')
    if name:
        subprocess.Popen(['python', 'face_capture.py', name])
        return render_template('register.html', message=f"Camera starting for {name}...")
    return redirect(url_for('index'))

@app.route('/download_report')
def download_report():
    file = "attendance.csv"
    return send_file(file, as_attachment=True)

@app.route('/archive_attendance')
def archive_attendance():
    source_file = "attendance.csv"
    history_folder = "history"
    if os.path.exists(source_file):
        if not os.path.exists(history_folder): os.makedirs(history_folder)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        dest_path = os.path.join(history_folder, f"attendance_backup_{timestamp}.csv")
        shutil.move(source_file, dest_path)
        # Create new blank CSV with headers
        with open(source_file, 'w') as f:
            f.write("Name,Date,Check-In,Check-Out,Total Hours,Status\n")
    return redirect(url_for('index'))

@app.route('/view_archives')
def view_archives():
    history_folder = "history"
    files = []
    if os.path.exists(history_folder):
        # Get list of all .csv files in the history folder
        files = [f for f in os.listdir(history_folder) if f.endswith('.csv')]
    return render_template('archives.html', files=files)

@app.route('/view_archive_file/<filename>')
def view_archive_file(filename):
    file_path = os.path.join("history", filename)
    try:
        df = pd.read_csv(file_path)
        data = df.to_dict(orient='records')
        return render_template('attendance.html', attendance=data, title=f"Archive: {filename}")
    except Exception as e:
        return f"Error reading archive: {e}"

if __name__ == "__main__":
    app.run(debug=True)