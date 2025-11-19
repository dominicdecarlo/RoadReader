import cv2
import numpy as np
import torch
# Monkeypatch torch.load to fix PyTorch 2.6+ breaking change regarding weights_only=True
_original_load = torch.load
def safe_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = safe_load

from ultralytics import YOLO
import time
import math
import argparse
import os
from threading import Thread

class VideoStream:
    """
    Dedicated thread for grabbing video frames to improve processing FPS.
    """
    def __init__(self, src=0, threaded=True):
        # Handle numeric strings for webcam index
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        self.stream = cv2.VideoCapture(src)
        if not self.stream.isOpened():
            print(f"Warning: Could not open video source {src}")
        self.grabbed, self.frame = self.stream.read()
        self.stopped = False
        self.threaded = threaded

    def start(self):
        if self.threaded:
            Thread(target=self.update, args=(), daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            if not self.stream.isOpened():
                continue
            grabbed, frame = self.stream.read()
            if not grabbed:
                self.stop()
            else:
                self.grabbed, self.frame = grabbed, frame

    def read(self):
        if not self.threaded:
            # For files, read synchronously
            self.grabbed, self.frame = self.stream.read()
            if not self.grabbed:
                self.stop()
        return self.frame

    def stop(self):
        self.stopped = True
        if self.stream.isOpened():
            self.stream.release()

class ObjectDetector:
    """
    Wrapper for YOLOv8 object detection.
    """
    def __init__(self, model_path='yolov8m.pt'):
        print(f"Loading Object Detector ({model_path})...")
        self.model = YOLO(model_path)
        # Classes relevant to driving
        # 0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck, 9: traffic light, 11: stop sign, 12: parking meter
        # Animals: 15: cat, 16: dog, 17: horse, 18: sheep, 19: cow
        # Debris/Obstacles: 24: backpack, 25: umbrella, 26: handbag, 28: suitcase, 39: bottle
        self.target_classes = [0, 1, 2, 3, 5, 7, 9, 11, 12, 15, 16, 17, 18, 19, 24, 25, 26, 28, 39]

    def determine_traffic_light_color(self, frame, box):
        """
        Determines the color of the traffic light using HSV color space.
        """
        x1, y1, x2, y2 = box
        # Ensure coordinates are within frame bounds
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return "Unknown"

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Define color ranges (H: 0-179, S: 0-255, V: 0-255)
        # Red has two ranges in HSV (0-10 and 160-180)
        red_lower1 = np.array([0, 70, 50])
        red_upper1 = np.array([10, 255, 255])
        red_lower2 = np.array([170, 70, 50])
        red_upper2 = np.array([180, 255, 255])
        
        yellow_lower = np.array([20, 70, 50])
        yellow_upper = np.array([35, 255, 255])
        
        green_lower = np.array([35, 70, 50])
        green_upper = np.array([85, 255, 255])

        # Create masks
        mask_red1 = cv2.inRange(hsv, red_lower1, red_upper1)
        mask_red2 = cv2.inRange(hsv, red_lower2, red_upper2)
        mask_red = cv2.add(mask_red1, mask_red2)
        
        mask_yellow = cv2.inRange(hsv, yellow_lower, yellow_upper)
        mask_green = cv2.inRange(hsv, green_lower, green_upper)

        # Count pixels
        red_pixels = cv2.countNonZero(mask_red)
        yellow_pixels = cv2.countNonZero(mask_yellow)
        green_pixels = cv2.countNonZero(mask_green)
        
        # Threshold to avoid noise
        pixel_threshold = 10 
        
        if red_pixels > pixel_threshold and red_pixels > yellow_pixels and red_pixels > green_pixels:
            return "Red Light"
        elif yellow_pixels > pixel_threshold and yellow_pixels > red_pixels and yellow_pixels > green_pixels:
            return "Yellow Light"
        elif green_pixels > pixel_threshold and green_pixels > red_pixels and green_pixels > yellow_pixels:
            return "Green Light"
        
        return "Traffic Light"

    def detect(self, frame):
        """
        Returns list of detections: {'box': [x1, y1, x2, y2], 'conf': float, 'cls': int, 'label': str, 'id': int}
        """
        # Use model.track to enable object tracking (persist=True for video)
        results = self.model.track(frame, persist=True, verbose=False, conf=0.15, tracker="bytetrack.yaml")
        detections = []
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                if cls_id in self.target_classes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    label = self.model.names[cls_id]
                    
                    # Get Track ID if available
                    track_id = int(box.id[0]) if box.id is not None else -1
                    
                    # Special handling for traffic lights
                    if cls_id == 9: # Traffic Light
                        color_label = self.determine_traffic_light_color(frame, [int(x1), int(y1), int(x2), int(y2)])
                        if color_label != "Unknown":
                            label = color_label

                    detections.append({
                        'box': [int(x1), int(y1), int(x2), int(y2)],
                        'conf': conf,
                        'cls': cls_id,
                        'label': label,
                        'id': track_id
                    })
        return detections

class LaneDetector:
    """
    Basic lane detection using Computer Vision techniques (Canny + Hough).
    """
    def __init__(self):
        pass

    def detect_lanes(self, frame):
        """
        Returns lane lines and an estimated lane center.
        """
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Region of Interest (ROI) - focus on the bottom half of the road
        mask = np.zeros_like(gray)
        polygon = np.array([[
            (0, height),
            (width, height),
            (width // 2 + 100, height // 2 + 50),
            (width // 2 - 100, height // 2 + 50)
        ]], np.int32)
        cv2.fillPoly(mask, polygon, 255)
        masked_gray = cv2.bitwise_and(gray, mask)

        # Edge Detection
        blur = cv2.GaussianBlur(masked_gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        # Hough Transform
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=50, maxLineGap=100)
        
        left_lines = []
        right_lines = []
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 - x1 == 0: continue # Avoid division by zero
                slope = (y2 - y1) / (x2 - x1)
                
                if abs(slope) < 0.5: continue # Ignore horizontal-ish lines
                
                if slope < 0:
                    left_lines.append((slope, y1 - slope * x1))
                else:
                    right_lines.append((slope, y1 - slope * x1))
        
        # Average lines
        left_lane = self.average_lines(left_lines, height)
        right_lane = self.average_lines(right_lines, height)
        
        lane_center = None
        lane_polygon = None
        
        if left_lane and right_lane:
            lane_center = (left_lane[0][0] + right_lane[0][0]) // 2 + (left_lane[1][0] + right_lane[1][0]) // 2
            lane_center //= 2
            
            # Create polygon for driveable area
            lane_polygon = np.array([
                left_lane[1], left_lane[0], right_lane[0], right_lane[1]
            ], np.int32)
        
        # Fallback if only one lane is detected (assume standard lane width or edge)
        elif left_lane:
             # Estimate right lane
             lane_polygon = np.array([
                left_lane[1], left_lane[0], 
                (width, left_lane[0][1]), (width, left_lane[1][1])
            ], np.int32)
        elif right_lane:
             # Estimate left lane
             lane_polygon = np.array([
                (0, right_lane[1][1]), (0, right_lane[0][1]),
                right_lane[0], right_lane[1]
            ], np.int32)

        return left_lane, right_lane, lane_center, lane_polygon

    def average_lines(self, lines, height):
        if not lines: return None
        avg_slope, avg_intercept = np.mean(lines, axis=0)
        y1 = height
        y2 = int(height * 0.65)
        x1 = int((y1 - avg_intercept) / avg_slope)
        x2 = int((y2 - avg_intercept) / avg_slope)
        return [(x1, y1), (x2, y2)]

class ThreatEvaluator:
    """
    Evaluates threats based on detections and lane info.
    """
    def __init__(self):
        self.prev_boxes = {} # ID tracking could be added here for better TTC
        self.frame_count = 0

    def assess(self, detections, lane_polygon, lane_center, frame_width, frame_height):
        threats = []
        warnings = []
        
        # Define danger zones
        # If no lane polygon, fallback to center screen
        use_polygon = lane_polygon is not None
        
        center_x_min = frame_width // 3
        center_x_max = 2 * frame_width // 3
        
        for obj in detections:
            x1, y1, x2, y2 = obj['box']
            obj_center_x = (x1 + x2) // 2
            obj_bottom_y = y2
            obj_width = x2 - x1
            obj_height = y2 - y1
            
            # Determine if object is in the driving lane
            in_lane = False
            if use_polygon:
                # Check if bottom center of object is inside the lane polygon
                # pointPolygonTest returns +ve (inside), -ve (outside), 0 (edge)
                dist = cv2.pointPolygonTest(lane_polygon, (obj_center_x, obj_bottom_y), False)
                if dist >= 0:
                    in_lane = True
            else:
                # Fallback: Center of screen
                if center_x_min < obj_center_x < center_x_max:
                    in_lane = True
            
            # State Detection: Parked vs Driving
            state = "Unknown"
            is_threat = False
            threat_msg = ""
            
            # Vehicle Logic
            if obj['label'] in ['car', 'truck', 'bus', 'motorcycle']:
                if in_lane:
                    state = "Driving"
                    # Threat if close
                    if obj_height > frame_height * 0.15:
                        is_threat = True
                        threat_msg = "COLLISION RISK"
                    else:
                        threat_msg = "Traffic"
                else:
                    state = "Parked"
                    # Non-threat usually, unless cutting in (not handled yet)
            
            # Pedestrian/Animal Logic
            elif obj['label'] in ['person', 'cat', 'dog', 'horse', 'sheep', 'cow']:
                if in_lane:
                    state = "On Road"
                    is_threat = True
                    threat_msg = "CRITICAL OBSTACLE"
                else:
                    state = "Roadside"
                    if obj_height > frame_height * 0.1:
                        is_threat = True
                        threat_msg = "CAUTION" # Close to road
            
            # Debris Logic
            elif obj['cls'] in [24, 25, 26, 28, 39]: # Debris classes
                 if in_lane:
                    state = "On Road"
                    is_threat = True
                    threat_msg = "DEBRIS"
            
            obj['state'] = state
            obj['is_threat'] = is_threat
            obj['threat_msg'] = threat_msg
            
            if is_threat:
                threats.append(obj)

        # Lane Departure Warning
        steering_suggestion = "CENTER"
        if lane_center:
            frame_center = frame_width // 2
            drift = lane_center - frame_center
            if abs(drift) > 50:
                if drift > 0:
                    warnings.append("DRIFTING RIGHT -> STEER LEFT")
                    steering_suggestion = "LEFT"
                else:
                    warnings.append("DRIFTING LEFT -> STEER RIGHT")
                    steering_suggestion = "RIGHT"
        
        return threats, warnings, steering_suggestion

class PathDrawer:
    """
    Handles drawing the HUD and overlays.
    """
    def __init__(self):
        pass

    def draw_hud(self, frame, detections, left_lane, right_lane, lane_center, threats, warnings, steering, fps):
        overlay = frame.copy()
        height, width = frame.shape[:2]
        
        # 1. Draw Lanes
        if left_lane:
            cv2.line(overlay, left_lane[0], left_lane[1], (255, 0, 0), 5)
        if right_lane:
            cv2.line(overlay, right_lane[0], right_lane[1], (255, 0, 0), 5)
            
        # 2. Draw Driving Path
        if left_lane and right_lane:
            # Create a green polygon for the path
            pts = np.array([left_lane[1], left_lane[0], right_lane[0], right_lane[1]], np.int32)
            cv2.fillPoly(overlay, [pts], (0, 255, 0))
            
        # Apply transparency
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        
        # 3. Draw Detections
        for obj in detections:
            x1, y1, x2, y2 = obj['box']
            color = (0, 255, 0) # Green (Safe)
            if obj.get('is_threat'):
                color = (0, 0, 255) # Red (Threat)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Label with ID and State
            label = f"{obj['label']}"
            if obj['id'] != -1:
                label += f" #{obj['id']}"
            
            if obj.get('state'):
                label += f" [{obj['state']}]"
                
            if obj.get('threat_msg'):
                label += f" | {obj['threat_msg']}"
            
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # 4. HUD Info
        # Top bar background
        cv2.rectangle(frame, (0, 0), (width, 60), (0, 0, 0), -1)
        
        # FPS
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Steering
        steer_color = (255, 255, 255)
        if steering == "LEFT": steer_color = (0, 0, 255)
        elif steering == "RIGHT": steer_color = (0, 0, 255)
        cv2.putText(frame, f"STEER: {steering}", (width // 2 - 100, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, steer_color, 2)
        
        # Warnings
        y_warn = 100
        for warn in warnings:
            cv2.putText(frame, warn, (50, y_warn), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            y_warn += 40

        return frame

def main():
    # --- Argument Parsing ---
    parser = argparse.ArgumentParser(description="RoadReader AI Assistant")
    parser.add_argument('--input', type=str, default='0', help="Path to input video file or webcam index (default: 0)")
    parser.add_argument('--output-dir', type=str, default='.', help="Directory to save output video (default: current dir)")
    parser.add_argument('--rotate', type=int, default=0, help="Rotate video: 0=None, 1=90CW, 2=180, 3=90CCW")
    args = parser.parse_args()

    # --- Configuration ---
    VIDEO_SOURCE = args.input
    ROTATE_CODE = args.rotate # 0: None, 1: 90CW, 2: 180, 3: 90CCW
    SAVE_OUTPUT = True
    
    # Prepare Output Path
    if args.output_dir != '.':
        os.makedirs(args.output_dir, exist_ok=True)
    
    if VIDEO_SOURCE.isdigit():
        output_filename = 'output_webcam.mp4'
    else:
        base_name = os.path.basename(VIDEO_SOURCE)
        name, ext = os.path.splitext(base_name)
        output_filename = f"{name}_processed.mp4"
    
    OUTPUT_FILE = os.path.join(args.output_dir, output_filename)
    
    # --- Initialization ---
    print(f"Initializing System... Input: {VIDEO_SOURCE}")
    
    # Disable threading for video files to ensure every frame is processed
    use_threading = VIDEO_SOURCE.isdigit() 
    video_stream = VideoStream(VIDEO_SOURCE, threaded=use_threading).start()
    time.sleep(1.0) # Allow camera to warm up
    
    detector = ObjectDetector()
    lane_detector = LaneDetector()
    threat_evaluator = ThreatEvaluator()
    path_drawer = PathDrawer()
    
    # Video Writer Setup
    frame = video_stream.read()
    if frame is None:
        print("Error: No video stream detected.")
        return

    height, width = frame.shape[:2]
    out = None
    if SAVE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(OUTPUT_FILE, fourcc, 20.0, (width, height))

    print("System Ready. Press 'q' to exit.")
    
    prev_time = time.time()
    
    try:
        while True:
            frame = video_stream.read()
            if frame is None:
                break
            
            # Rotate frame if needed
            if ROTATE_CODE == 1:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif ROTATE_CODE == 2:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif ROTATE_CODE == 3:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                
            # 1. Object Detection
            detections = detector.detect(frame)
            
            # 2. Lane Detection
            left_lane, right_lane, lane_center, lane_polygon = lane_detector.detect_lanes(frame)
            
            # 3. Threat Assessment
            threats, warnings, steering = threat_evaluator.assess(detections, lane_polygon, lane_center, width, height)
            
            # 4. FPS Calculation
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time)
            prev_time = curr_time
            
            # 5. Draw HUD
            processed_frame = path_drawer.draw_hud(frame, detections, left_lane, right_lane, lane_center, threats, warnings, steering, fps)
            
            # 6. Display & Save
            cv2.imshow("RoadReader AI Assistant", processed_frame)
            if out:
                # Resize output writer if dimensions changed due to rotation
                if out.get(cv2.CAP_PROP_FRAME_WIDTH) != processed_frame.shape[1] or out.get(cv2.CAP_PROP_FRAME_HEIGHT) != processed_frame.shape[0]:
                     out.release()
                     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                     out = cv2.VideoWriter(OUTPUT_FILE, fourcc, 20.0, (processed_frame.shape[1], processed_frame.shape[0]))
                out.write(processed_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                ROTATE_CODE = (ROTATE_CODE + 1) % 4
                print(f"Rotation changed to: {ROTATE_CODE}")
                
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        video_stream.stop()
        if out:
            out.release()
        cv2.destroyAllWindows()
        print("System Shutdown.")

if __name__ == "__main__":
    main()
