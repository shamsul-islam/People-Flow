import cv2
import numpy as np
from sort import Sort
from utils import is_crossing_line, draw_lines,draw_paths, draw_info, update_heatmap

# Initialize video
video_path = "input/people-walking.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"❌ Failed to open video file: {video_path}")
    exit()

# Initialize SORT tracker and HOG detector
tracker = Sort()
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# Define counting lines
line_up = (0, 200)
line_down = (0, 300)

counts = {"in": 0, "out": 0}
heatmap = None
object_tracks = {}

# Video writer
output_video = cv2.VideoWriter(
    "output_with_heatmap.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    20,
    (int(cap.get(3)), int(cap.get(4)))
)

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("⚠️ Frame not read correctly or end of video.")
        break

    frame_height, frame_width = frame.shape[:2]

    # Detect people
    people, _ = hog.detectMultiScale(frame, winStride=(4, 4), padding=(8, 8), scale=1.05)
    print(f"Detected {len(people)} people")

    dets = []
    for (x, y, w, h) in people:
        dets.append([x, y, x + w, y + h, 0.9])  # dummy confidence

    # Track objects
    if dets:
        tracks = tracker.update(np.array(dets))
    else:
        tracks = np.empty((0, 5))

    for track in tracks:
        x1, y1, x2, y2, track_id = [int(t) for t in track]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        if track_id not in object_tracks:
            object_tracks[track_id] = []
        object_tracks[track_id].append((cx, cy))

        # Count "in" or "out"
        if is_crossing_line(object_tracks[track_id], line_up, direction="down"):
            counts["in"] += 1
        elif is_crossing_line(object_tracks[track_id], line_down, direction="up"):
            counts["out"] += 1

        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, f"ID:{track_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        heatmap = update_heatmap(heatmap, frame.shape[:2], (cx, cy))

    # Draw lines and info
    draw_lines(frame, line_up, line_down)
    draw_info(frame, counts)

    # Draw paths
    draw_paths(frame, object_tracks)

    # Overlay heatmap if available
    if heatmap is not None:
        overlay = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)
        frame = overlay

    # Write frame to output video
    output_video.write(frame)

    # Optional: Show the frame live
    # cv2.imshow("People Flow", frame)
    # if cv2.waitKey(1) == 27:
    #     break

cap.release()
output_video.release()
cv2.destroyAllWindows()

# Save final heatmap image
if heatmap is not None:
    cv2.imwrite("heatmap.png", heatmap)
    print("✅ heatmap.png saved.")
else:
    print("⚠️ No heatmap generated.")

print(f"\nFinal summary:")
print(f"Total IN count: {counts['in']}")
print(f"Total OUT count: {counts['out']}")
