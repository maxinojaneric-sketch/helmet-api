import cv2
import os
from datetime import datetime
from ultralytics import YOLO

# Import our custom logger
from utils.logger import log_helmet_detection


class HelmetDetector:
    """
    Modular pipeline for detecting helmets in video feeds using YOLO and OpenCV.
    Designed to be integrated into broader systems like a Smart Traffic Controller.
    """

    def __init__(self, model_path: str = "models/cvsu_helmet_v8s.pt", conf_threshold: float = 0.5):
        """
        Initializes the HelmetDetector with a YOLO model.

        Args:
            model_path (str): Path to the YOLO model weights.
            conf_threshold (float): Minimum confidence threshold for detections.
        """
        self.conf_threshold = conf_threshold

        if not os.path.exists(model_path):
            print(f"Warning: Model file not found at {model_path}.")

        # Load the custom YOLO model
        self.model = YOLO(model_path)

    def process_frame(self, frame):
        """
        Processes a single frame for helmet detection.

        Args:
            frame: OpenCV image frame.

        Returns:
            processed_frame: The frame with bounding boxes drawn.
            frame_detections: List of detection telemetry dictionaries.
            helmet_count: Total number of helmets detected in this frame.
        """
        # Run YOLO inference
        results = self.model(frame, conf=self.conf_threshold, verbose=False)

        helmet_count = 0
        frame_detections = []

        # Results is a list of Results objects (usually one for one frame)
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Get bounding box coordinates and confidence
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])

                # Get the actual class name from the model
                class_name = self.model.names.get(cls, f"Class_{cls}")

                # Increment count only if it's a helmet
                if class_name == 'helmet':
                    helmet_count += 1

                # Store detection info for telemetry
                frame_detections.append({
                    "class_id": cls,
                    "class_name": class_name,
                    "confidence_score": conf,
                    "bbox": [x1, y1, x2, y2]
                })

                # Set bounding box color based on class
                # Green = helmet, Red = no_helmet, Blue = everything else
                if class_name == 'helmet':
                    color = (0, 255, 0)
                elif class_name == 'no_helmet':
                    color = (0, 0, 255)
                else:
                    color = (255, 0, 0)

                # Draw bounding box and dynamic label
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{class_name}: {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return frame, frame_detections, helmet_count

    def process_video_stream(self, source, display: bool = True):
        """
        Runs the video processing loop, processing frames from the given source.

        Args:
            source (str | int): Video source (e.g., 0 for webcam, or path to video file).
            display (bool): Whether to display the processed video frames using cv2.imshow.
        """
        # Convert numeric strings to integers for webcam usage
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            print(f"Error: Cannot open video source: {source}")
            return

        print(f"Starting video processing from source: {source}")

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                timestamp = datetime.now()

                # Process the frame
                processed_frame, frame_detections, helmet_count = self.process_frame(
                    frame)

                # Log telemetry data if any objects are detected
                if len(frame_detections) > 0:
                    log_helmet_detection(
                        timestamp, helmet_count, frame_detections)

                if display:
                    # Display the annotated frame
                    cv2.imshow('Helmet Detection Stream', processed_frame)
                    # Press 'q' to quit
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("Quitting video processing loop.")
                        break

        finally:
            # Clean up resources
            cap.release()
            cv2.destroyAllWindows()
            print("Video source released.")
