import os
import cv2
import mediapipe as mp
import numpy as np
import csv
from tqdm import tqdm

# Initialize MediaPipe Holistic
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Dataset Paths
DATASET_DIR = r"Enter path to the Dataset folder"
CSV_PATH = os.path.join(DATASET_DIR, "INCLUDE_Labels.csv")

# Only extract the most critical landmarks to save Kaggle memory
# Face: ~40 points around lips/eyes, Pose: Upper body, Hands: All 21
def extract_keypoints(results):
    # Hands (21 * 3 = 63 points each)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    
    # Pose (Taking only top 23 landmarks - upper body/arms/face baseline)
    pose = np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark][:23]).flatten() if results.pose_landmarks else np.zeros(23*3)
    
    # Face (Taking only a subset of expressive landmarks if needed, or simplified to 0 for speed if hands/pose are enough)
    # To keep the tensor extremely lightweight and fast, we will prioritize Hands and upper Pose.
    
    return np.concatenate([pose, lh, rh])

def process_dataset():
    print(f"Scanning directory: {DATASET_DIR}")
    
    csv_data = [] # Stores [Path, Label]
    
    # Recursively find all MOV and MP4 files
    vid_files = []
    for root, dirs, files in os.walk(DATASET_DIR):
        for file in files:
            ext = file.lower()
            if ext.endswith(".mov") or ext.endswith(".mp4"):
                vid_files.append(os.path.join(root, file))
                
    print(f"Found {len(vid_files)} video files. Starting extraction...")
    
    # Process each video
    for file_path in tqdm(vid_files, desc="Extracting Poses"):
        npy_path = file_path.rsplit('.', 1)[0] + '.npy'
        
        # Skip if already processed (allows resuming)
        if os.path.exists(npy_path):
            pass
        else:
            cap = cv2.VideoCapture(file_path)
            frames_data = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                # Convert BGR to RGB for MediaPipe
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                
                # Make prediction
                results = holistic.process(image)
                
                # Extract keypoints
                keypoints = extract_keypoints(results)
                frames_data.append(keypoints)
                
            cap.release()
            
            # Save the sequence
            if len(frames_data) > 0:
                np.save(npy_path, np.array(frames_data))
        
        # Extract the Label from the Folder Name (e.g., "1. loud" -> "loud")
        parent_dir = os.path.basename(os.path.dirname(file_path))
        label_parts = parent_dir.split(" ")
        label = label_parts[1] if len(label_parts) > 1 else parent_dir
        
        # Relative path for the CSV
        rel_npy_path = os.path.relpath(npy_path, DATASET_DIR).replace('\\', '/')
        csv_data.append([rel_npy_path, label])
        
    holistic.close()
    
    # Write the CSV file
    print(f"Writing labels to {CSV_PATH}")
    with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Tensor_Path", "Label"])
        writer.writerows(csv_data)
        
    print("\nExtraction Complete! The dataset is ready for Kaggle uploading.")

if __name__ == "__main__":
    process_dataset()
