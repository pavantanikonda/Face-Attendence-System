import sys
import cv2
import os

# Check if a name was passed from the website (app.py)
if len(sys.argv) > 1:
    name = sys.argv[1]
else:
    # This is a fallback in case you run the script manually
    name = input("Enter Name: ")
path = os.path.join("dataset" , name)

if not os.path.exists(path):
    os.makedirs(path)

cam = cv2.VideoCapture(0)
count = 0

while True:
        ret, frame = cam.read()
        
        # --- Update starts here ---
        # 1. Display the counter on the camera window
        cv2.putText(frame, f"Capturing: {count}/50", (30, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("Capture Face", frame)

        # 2. Save the image and increment count
        cv2.imwrite(f"{path}/{count}.jpg", frame)
        count += 1

        if count == 50:
            break
            
        if cv2.waitKey(1) == 27:
            break

    # 3. Cleanup and Automatic Training
cam.release()
cv2.destroyAllWindows()
    
print("✅ Images captured successfully!")
print("🤖 Starting AI Training... Please wait.")
    
import subprocess
subprocess.run(["python", "train_model.py"])
    
print("✨ Training Complete! System is ready.")