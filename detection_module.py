"""
Indus AI - PPE Detection System
Detection Module: Live PPE Monitoring
"""

import cv2
import logging
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from ultralytics import YOLO
from config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PPEDetector:
    """PPE Detection class for real-time monitoring"""
    
    # Class index to name mapping (based on trained model)
    CLASS_MAPPING = {
        0: "Head Cover",
        2: "Gloves",
        # 3: Face Shield - Not needed for this project
        4: "Shoe Cover",
        5: "Labcoat"       # Class 5 is labcoat (confirmed)
    }
    
    # PPE colors for visualization (BGR format)
    PPE_COLORS = {
        "Head Cover": (255, 0, 255),      # Magenta
        "Gloves": (0, 255, 0),            # Green
        "Shoe Cover": (0, 165, 255),      # Orange
        "Labcoat": (255, 200, 100),       # Light blue
    }
    
    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45
    ):
        """
        Initialize PPE Detector
        
        Args:
            model_path: Path to the trained YOLO model
            confidence_threshold: Confidence threshold for detections
            iou_threshold: IOU threshold for NMS
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.model = None
        self.class_names = Config.PPE_CLASSES
        
        self.load_model()
    
    def load_model(self) -> bool:
        """
        Load the trained YOLO model
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Loading model from: {self.model_path}")
            self.model = YOLO(self.model_path)
            
            # Use our class mapping instead of model's names
            logger.info(f"Using class mapping: {self.CLASS_MAPPING}")
            logger.info(f"Detected PPE items: {list(self.CLASS_MAPPING.values())}")
            
            logger.info("Model loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            return False
    
    def detect(
        self,
        image: np.ndarray,
        visualize: bool = True
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Perform PPE detection on an image
        
        Args:
            image: Input image (numpy array)
            visualize: Whether to draw detections on image
        
        Returns:
            Tuple of (annotated_image, detections_list)
        """
        if self.model is None:
            logger.error("Model not loaded")
            return image, []
        
        try:
            # Run inference
            results = self.model.predict(
                image,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                verbose=False
            )
            
            # Process results
            detections = []
            annotated_image = image.copy()
            
            if len(results) > 0:
                result = results[0]
                
                # Extract boxes, confidences, and class IDs
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    
                    # Debug: Log all detected class IDs
                    logger.info(f"Detected class IDs: {class_ids.tolist()}")
                    
                    for box, conf, class_id in zip(boxes, confidences, class_ids):
                        x1, y1, x2, y2 = map(int, box)
                        # Map class ID to proper name
                        class_name = self.CLASS_MAPPING.get(class_id, f"Unknown-{class_id}")
                        
                        # Skip unknown/unmapped classes
                        if not class_name or class_name.startswith("Unknown"):
                            logger.debug(f"Skipping unmapped class ID: {class_id}")
                            continue
                        
                        detection = {
                            'class': class_name,
                            'confidence': float(conf),
                            'bbox': [x1, y1, x2, y2],
                            'class_id': int(class_id)
                        }
                        detections.append(detection)
                        
                        # Draw bounding box and label if visualization is enabled
                        if visualize:
                            color = self.PPE_COLORS.get(class_name, (255, 255, 255))
                            
                            # Draw box
                            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
                            
                            # Prepare label
                            label = f"{class_name}: {conf:.2f}"
                            
                            # Get label size
                            (label_width, label_height), baseline = cv2.getTextSize(
                                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                            )
                            
                            # Draw label background
                            cv2.rectangle(
                                annotated_image,
                                (x1, y1 - label_height - 10),
                                (x1 + label_width, y1),
                                color,
                                -1
                            )
                            
                            # Draw label text
                            cv2.putText(
                                annotated_image,
                                label,
                                (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 0, 0),
                                2
                            )
            
            return annotated_image, detections
            
        except Exception as e:
            logger.error(f"Error during detection: {str(e)}")
            return image, []
    
    def detect_video(
        self,
        video_source: Any,
        output_path: Optional[str] = None,
        display: bool = True,
        frame_skip: int = 0
    ) -> None:
        """
        Perform PPE detection on video stream
        
        Args:
            video_source: Video source (file path, URL, or camera index)
            output_path: Optional path to save output video
            display: Whether to display the video
            frame_skip: Number of frames to skip between detections
        """
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            logger.error(f"Failed to open video source: {video_source}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Initialize video writer if output path is provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
        try:
            logger.info("Starting video detection...")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Skip frames if specified
                if frame_count % (frame_skip + 1) == 0:
                    annotated_frame, detections = self.detect(frame, visualize=True)
                    
                    # Add detection count to frame
                    text = f"PPE Items Detected: {len(detections)}"
                    cv2.putText(
                        annotated_frame,
                        text,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )
                else:
                    annotated_frame = frame
                
                # Write frame to output video
                if writer:
                    writer.write(annotated_frame)
                
                # Display frame
                if display:
                    cv2.imshow('PPE Detection', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                frame_count += 1
            
            logger.info(f"Processed {frame_count} frames")
            
        finally:
            cap.release()
            if writer:
                writer.release()
            if display:
                cv2.destroyAllWindows()
    
    def get_ppe_compliance_status(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Check PPE compliance based on detections
        
        Args:
            detections: List of detection dictionaries
        
        Returns:
            Dictionary with compliance status
        """
        # Required PPE items (only these 4, excluding Polythene Bag)
        required_items = {"Labcoat", "Gloves", "Head Cover", "Shoe Cover"}
        
        # Get detected items (only count required items, ignore others like Polythene Bag)
        detected_items = set([d['class'] for d in detections if d['class'] in required_items])
        
        # Find missing required items
        missing_items = required_items - detected_items
        
        # Calculate compliance percentage: (detected required items / total required items) * 100
        compliance_percentage = (len(detected_items) / len(required_items)) * 100 if required_items else 0
        
        compliance_status = {
            'compliant': len(missing_items) == 0,
            'detected_items': list(detected_items),
            'missing_items': list(missing_items),
            'compliance_percentage': compliance_percentage,
            'total_detections': len(detections)
        }
        
        return compliance_status


class VideoStreamDetector:
    """Class for handling webcam or video stream detection"""
    
    def __init__(self, detector: PPEDetector):
        """
        Initialize Video Stream Detector
        
        Args:
            detector: PPEDetector instance
        """
        self.detector = detector
        self.is_running = False
    
    def start_stream(self, camera_index: int = 0):
        """
        Start detection on camera stream
        
        Args:
            camera_index: Camera index (default: 0)
        """
        self.is_running = True
        self.detector.detect_video(camera_index, display=True)
    
    def stop_stream(self):
        """Stop the video stream"""
        self.is_running = False


if __name__ == "__main__":
    # Test the detection module
    from config import Config
    
    model_path = Config.get_trained_model_path()
    
    if model_path:
        detector = PPEDetector(model_path)
        print(f"Detector initialized with model: {model_path}")
        print(f"Classes: {detector.class_names}")
    else:
        print("No trained model found. Please train a model first.")
