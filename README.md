# Real-Time Multiple Object Tracking with YOLOv8 and DeepSORT

This project builds a real-time object tracking system combining **YOLOv8** (for fast, state-of-the-art object detection) and **DeepSORT** (for tracking identities over time using motion states and appearance metrics).

Designed to be applied to datasets like the **Multiple Object Tracking (MOT) Benchmark Challenge**, it prioritizes speed for real-time video analytics while accurately maintaining tracking identities across fast moving frames.

## 🚀 Key Features
- **YOLOv8n Detection**: Uses the fastest variant of YOLOv8 to guarantee real-time framerates.
- **DeepSORT Real-Time**: Implements DeepSORT with a lightweight visual embedder (`MobileNet`) to prevent the tracking process from bottlenecking the system.
- **Real-Time Visualization**: Generates continuous bounding boxes, UI display for identities, and an active FPS ticker.

## 🛠️ Project Setup

### 1. Create a Virtual Environment (Optional but recommended)
It's highly recommended to use a virtual environment or Conda environment to avoid conflict with other dependencies.

```bash
# Using standard Python venv
python -m venv venv
venv\Scripts\activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

*(Note: Depending on your PC, you may want to install PyTorch with CUDA support if you have an Nvidia GPU. Look up the proper command at [PyTorch's website](https://pytorch.org/).)*

### 3. Fetch the MOT Challenge Dataset
The dataset for this project corresponds to the Multiple Object Tracking (MOT) Benchmark Challenge Dataset.
Since the dataset is comprised of large video directories, you can download a sample or the full challenge set from their official site:

1. Visit [MOTChallenge Data](https://motchallenge.net/data/MOT17/)
2. Download a sample clip. Inside the zip, you will find sequences with `.mp4` or folder of images depending on the challenge year.

Alternatively, you can test this on **any local video** by providing its path!

### 4. Running the Tracker

Run the script from your terminal:
```bash
python main.py --input path/to/your/video.mp4 --output tracking_result.mp4 --conf 0.4
```

#### Arguments
- `--input` or `-i`: The path to the video file you wish to process.
- `--output` or `-o`: Where you want to save the final tracked mp4 video (default: `output_tracked.mp4`).
- `--conf` or `-c`: YOLO confidence threshold mapping. Increase if getting false positives, decrease if the model misses persons (default: 0.5).

## 💡 How this works:
1. **YOLO Detection Loop:** Every frame is passed to YOLOv8, which extracts bounding boxes and confidence scores for class 0 (`person`).
2. **DeepSORT Tracking Loop:** Detections are translated into DeepSORT embeddings, where a Kalman filter predicts the object's next position. Visual embedding matching handles object occlusion or temporary overlapping.
3. **Visualization:** OpenCV overlays customized visual elements based on established active Tracks.

## 🆕 Recent Updates

We recently updated `main.py` to support real-time phone camera tracking, data logging, and on-screen overlays. Here are the exact code changes and a detailed explanation:

### 1. Defaulting to Phone Camera Stream
**What Changed:** We modified the argument parser to default to your connected Android Webcam. We also added logic to gracefully convert camera indexes from strings to integers.
```python
# Before
parser.add_argument("--input", "-i", type=str, default="13258882-uhd_3840_2160_30fps.mp4", help="Path to input video")

cap = cv2.VideoCapture(input_path)

# After
parser.add_argument("--input", "-i", type=str, default="1", help="Path to input video or camera index (e.g., '1' for Android Webcam)")

input_source = int(input_path) if input_path.isdigit() else input_path
cap = cv2.VideoCapture(input_source)
```
**Explanation:** `cv2.VideoCapture()` requires an `integer` (like `0` or `1`) to open a webcam stream, but requires a `string` to open a video file. This fix parses the input to check if it's a digit and safely handles both use cases. Setting the default to `"1"` automatically pairs the system with your Android phone webcam.

### 2. CSV Data Logging
**What Changed:** We introduced the `csv` module to maintain a persistent log of detected objects.
```python
# Initialization (Before the tracking loop)
csv_file_path = "detected_objects.csv"
file_exists = os.path.isfile(csv_file_path)
with open(csv_file_path, mode='a', newline='') as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow(["ID", "Object Name", "Time Detected"])

logged_track_ids = set()

# Inside the tracking loop
class_name = track.get_det_class() or "unknown"

if track_id not in logged_track_ids:
    logged_track_ids.add(track_id)
    with open(csv_file_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([track_id, class_name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
```
**Explanation:** 
- We create a file `detected_objects.csv` and write the header `["ID", "Object Name", "Time Detected"]` if it doesn't already exist.
- We maintain a `logged_track_ids` set. As DeepSORT tracks an object, it assigns it a persistent `track_id`. By checking if this ID is in our set, we ensure we only log the object *once* when it is first confirmed, rather than logging it thousands of times across every frame.
- `track.get_det_class()` attempts to fetch the label of the object ("person", "car") originally passed by the YOLO model to the DeepSORT embedder.

### 3. Live On-Screen Overlay
**What Changed:** We added a semi-transparent HUD (Heads Up Display) to the right side of the screen to list actively tracked objects.
```python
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
```
**Explanation:**
- We keep a dictionary `current_objects` that updates every frame with the IDs and class names of objects *currently* in the camera's view.
- To make the text readable against complex backgrounds, we draw a black rectangle on a copy of the frame (`overlay`), and blend it back into the original frame at 50% opacity using `cv2.addWeighted`.
- Finally, we loop through `current_objects` and print them line-by-line using `cv2.putText()`, incrementing the `list_y` (vertical position) by `25` pixels for every new item.
