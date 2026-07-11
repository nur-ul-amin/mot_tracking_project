import cv2
import argparse
import time
import csv
import os
from datetime import datetime
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

def process_video(input_path, output_path, yolo_model="yolov8n.pt", conf_threshold=0.5):
    print(f"Loading YOLO model: {yolo_model}")
    model = YOLO(yolo_model) 

    print("Initializing DeepSORT Tracker...")
    tracker = DeepSort(
        max_age=30,
        n_init=3,
        nms_max_overlap=1.0,
        max_cosine_distance=0.2,
        nn_budget=None,
        override_track_class=None,
        embedder="mobilenet", 
        half=True, 
        bgr=True,
        embedder_gpu=True
    )

    # Initialize CSV logging
    csv_file_path = "detected_objects.csv"
    file_exists = os.path.isfile(csv_file_path)
    with open(csv_file_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["ID", "Object Name", "Time Detected"])

    logged_track_ids = set()

    input_source = int(input_path) if input_path.isdigit() else input_path
    cap = cv2.VideoCapture(input_source)
    if not cap.isOpened():
        print(f"Error: Cannot open video source {input_path}")
        return
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    if fps == 0:
        fps = 30.0

    print(f"Video initialized: {width}x{height} @ {fps}fps")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    start_time = time.time()

    print("Starting processing... Press 'q' in the display window to stop.")
    
    # Optimize screen resolution by creating a resizable window
    cv2.namedWindow('MOT - Real-Time YOLOv8 + DeepSORT', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('MOT - Real-Time YOLOv8 + DeepSORT', 1280, 720)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
 
        results = model(frame, verbose=False)[0]
        
        detections = []
        for det in results.boxes.data.tolist():
            x1, y1, x2, y2, conf, class_id = det
            
            # Target classes from COCO: Person (0), Car (2), Motorcycle (3), Bus (5), Truck (7)
            target_classes = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

            if int(class_id) in target_classes and conf > conf_threshold:
                w = x2 - x1
                h = y2 - y1
                class_name = target_classes[int(class_id)]
                detections.append(([x1, y1, w, h], conf, class_name))

        tracks = tracker.update_tracks(detections, frame=frame)

        # 3. Visualization
        current_objects = {}
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            class_name = track.get_det_class() or "unknown"
            current_objects[track_id] = class_name
            
            # Log to CSV if new
            if track_id not in logged_track_ids:
                logged_track_ids.add(track_id)
                with open(csv_file_path, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([track_id, class_name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])

            ltrb = track.to_ltrb() 

            x1, y1, x2, y2 = map(int, ltrb)
 
            color = (int((int(track_id) * 50) % 255), int((int(track_id) * 100) % 255), int((int(track_id) * 150) % 255))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
            label = f"ID: {track_id} {class_name}"
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Draw currently detected objects list on the right side
        list_x = max(10, width - 250)
        list_y = 30
        
        # Draw a semi-transparent background for the list
        overlay = frame.copy()
        cv2.rectangle(overlay, (list_x - 10, 10), (width, list_y + len(current_objects) * 25 + 10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        cv2.putText(frame, "Currently Detected:", (list_x, list_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        list_y += 30
        for t_id, t_class in current_objects.items():
            text = f"ID {t_id}: {t_class}"
            cv2.putText(frame, text, (list_x, list_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            list_y += 25

        elapsed_time = time.time() - start_time
        current_fps = frame_count / elapsed_time
        cv2.putText(frame, f"FPS: {current_fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        out.write(frame)

        cv2.imshow('MOT - Real-Time YOLOv8 + DeepSORT', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Process interrupted by user.")
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"\nProcessing complete! ")
    print(f"Total frames processed: {frame_count}")
    print(f"Average processing FPS: {current_fps:.2f}")
    print(f"Result saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time Multiple Object Tracking with YOLOv8 & DeepSORT")
    parser.add_argument("--input", "-i", type=str, default="1", help="Path to input video or camera index (e.g., '1' for Android Webcam)")
    parser.add_argument("--output", "-o", type=str, default="output_tracked.mp4", help="Path to save output video")
    parser.add_argument("--conf", "-c", type=float, default=0.5, help="YOLO confidence threshold")
    
    args = parser.parse_args()
    
    process_video(args.input, args.output, conf_threshold=args.conf)
