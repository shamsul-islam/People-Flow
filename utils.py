import cv2
import numpy as np

def draw_lines(frame, line_up, line_down):
    cv2.line(frame, line_up, (line_up[0] + 200, line_up[1]), (0, 255, 0), 2)
    cv2.line(frame, line_down, (line_down[0] + 200, line_down[1]), (0, 0, 255), 2)

def draw_paths(frame, object_tracks):
    for track_id, path in object_tracks.items():
        for i in range(1, len(path)):
            cv2.line(frame, path[i - 1], path[i], (255, 255, 0), 1)

def draw_info(frame, counts):
    cv2.putText(frame, f"In: {counts['in']}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Out: {counts['out']}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

def is_crossing_line(path, line_point, direction="down", threshold=10):
    if len(path) < 2:
        return False
    y_coords = [p[1] for p in path[-2:]]
    if direction == "down":
        return y_coords[0] < line_point[1] <= y_coords[1]
    elif direction == "up":
        return y_coords[0] > line_point[1] >= y_coords[1]
    return False

def update_heatmap(heatmap, shape, point):
    if heatmap is None:
        heatmap = np.zeros((shape[0], shape[1]), dtype=np.uint8)
    x, y = point
    if 0 <= y < shape[0] and 0 <= x < shape[1]:
        heatmap[y, x] = min(255, heatmap[y, x] + 10)
    return heatmap
