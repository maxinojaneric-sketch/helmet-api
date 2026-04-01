import json
import logging
import os
from datetime import datetime
from typing import List, Dict, Any

# Configure the logger
logging.basicConfig(level=logging.INFO)
telemetry_logger = logging.getLogger("HelmetTelemetry")

def log_helmet_detection(timestamp: datetime, helmet_count: int, detections: List[Dict[str, Any]], log_dir: str = "logs"):
    """
    Logs helmet detection events as structured telemetry data.

    Args:
        timestamp (datetime): The time of detection.
        helmet_count (int): Number of helmets detected in the frame.
        detections (List[Dict[str, Any]]): List of detection dictionaries containing 'confidence_score' and other info.
        log_dir (str): Directory where the telemetry files will be saved.
    """
    os.makedirs(log_dir, exist_ok=True)
    
    # Structure the telemetry data
    telemetry_data = {
        "timestamp": timestamp.isoformat(),
        "helmet_count": helmet_count,
        "detections": detections
    }
    
    # Log to standard output/console
    telemetry_logger.info(f"Telemetry Event: {json.dumps(telemetry_data)}")
    
    # Also append to a JSONL log file for structured storage
    log_file = os.path.join(log_dir, f"telemetry_{timestamp.strftime('%Y-%m-%d')}.jsonl")
    try:
        with open(log_file, "a") as f:
            f.write(json.dumps(telemetry_data) + "\n")
    except Exception as e:
        telemetry_logger.error(f"Failed to write telemetry data to {log_file}: {e}")
