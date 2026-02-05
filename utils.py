"""
Indus AI - PPE Detection System
Utility Functions
"""

import os
import logging
import streamlit as st
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
import yaml


def setup_logger(name: str, log_file: Optional[str] = None, level=logging.INFO):
    """
    Setup logger with file and console handlers
    
    Args:
        name: Logger name
        log_file: Optional log file path
        level: Logging level
    
    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def load_secrets():
    """
    Load secrets from Streamlit secrets or environment variables
    
    Returns:
        Dictionary with secrets
    """
    secrets = {}
    
    # Try to load from Streamlit secrets
    if hasattr(st, 'secrets'):
        try:
            secrets['roboflow_api_key'] = st.secrets.get('ROBOFLOW_API_KEY', '')
            secrets['roboflow_project_id'] = st.secrets.get('ROBOFLOW_PROJECT_ID', 'pharma')
            secrets['roboflow_version'] = st.secrets.get('ROBOFLOW_VERSION', 1)
        except:
            pass
    
    # Fallback to environment variables
    if not secrets.get('roboflow_api_key'):
        secrets['roboflow_api_key'] = os.getenv('ROBOFLOW_API_KEY', '')
    if not secrets.get('roboflow_project_id'):
        secrets['roboflow_project_id'] = os.getenv('ROBOFLOW_PROJECT_ID', 'pharma')
    if not secrets.get('roboflow_version'):
        secrets['roboflow_version'] = int(os.getenv('ROBOFLOW_VERSION', '1'))
    
    return secrets


def save_uploaded_file(uploaded_file, save_dir: str) -> Optional[str]:
    """
    Save uploaded file to directory
    
    Args:
        uploaded_file: Streamlit uploaded file object
        save_dir: Directory to save the file
    
    Returns:
        Path to saved file or None
    """
    try:
        save_path = Path(save_dir) / uploaded_file.name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        return str(save_path)
    except Exception as e:
        st.error(f"Error saving file: {str(e)}")
        return None


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human readable format
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def create_session_state_key(key: str) -> str:
    """
    Create a unique session state key
    
    Args:
        key: Base key name
    
    Returns:
        Unique session state key
    """
    return f"indus_ai_{key}"


def initialize_session_state():
    """Initialize Streamlit session state variables"""
    defaults = {
        'training_in_progress': False,
        'training_complete': False,
        'dataset_downloaded': False,
        'model_loaded': False,
        'detection_active': False,
        'current_epoch': 0,
        'total_epochs': 100,
        'training_progress': 0,
        'dataset_path': None,
        'model_path': None,
        'detections': [],
        'compliance_status': None
    }
    
    for key, value in defaults.items():
        session_key = create_session_state_key(key)
        if session_key not in st.session_state:
            st.session_state[session_key] = value


def get_session_value(key: str, default=None):
    """
    Get value from session state
    
    Args:
        key: Session state key
        default: Default value if key doesn't exist
    
    Returns:
        Session state value
    """
    session_key = create_session_state_key(key)
    return st.session_state.get(session_key, default)


def set_session_value(key: str, value):
    """
    Set value in session state
    
    Args:
        key: Session state key
        value: Value to set
    """
    session_key = create_session_state_key(key)
    st.session_state[session_key] = value


def read_yaml(file_path: str) -> Optional[Dict[str, Any]]:
    """
    Read YAML file
    
    Args:
        file_path: Path to YAML file
    
    Returns:
        Dictionary with YAML contents or None
    """
    try:
        with open(file_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        logging.error(f"Error reading YAML file: {str(e)}")
        return None


def write_yaml(data: Dict[str, Any], file_path: str) -> bool:
    """
    Write dictionary to YAML file
    
    Args:
        data: Dictionary to write
        file_path: Path to output file
    
    Returns:
        True if successful, False otherwise
    """
    try:
        with open(file_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
        return True
    except Exception as e:
        logging.error(f"Error writing YAML file: {str(e)}")
        return False


def get_timestamp() -> str:
    """
    Get current timestamp as string
    
    Returns:
        Timestamp string
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def create_report(detections: list, compliance_status: dict) -> str:
    """
    Create a text report of detection results
    
    Args:
        detections: List of detections
        compliance_status: Compliance status dictionary
    
    Returns:
        Report string
    """
    report = []
    report.append("=" * 50)
    report.append("INDUS AI - PPE DETECTION REPORT")
    report.append("=" * 50)
    report.append(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    report.append(f"Total Detections: {len(detections)}")
    report.append(f"Compliance Status: {'✓ COMPLIANT' if compliance_status.get('compliant') else '✗ NON-COMPLIANT'}")
    report.append(f"Compliance Percentage: {compliance_status.get('compliance_percentage', 0):.1f}%")
    report.append("")
    
    if compliance_status.get('detected_items'):
        report.append("Detected PPE Items:")
        for item in compliance_status.get('detected_items', []):
            report.append(f"  ✓ {item}")
    
    if compliance_status.get('missing_items'):
        report.append("")
        report.append("Missing PPE Items:")
        for item in compliance_status.get('missing_items', []):
            report.append(f"  ✗ {item}")
    
    report.append("")
    report.append("=" * 50)
    
    return "\n".join(report)


def create_detection_summary(detections: list) -> Dict[str, int]:
    """
    Create summary of detections by class
    
    Args:
        detections: List of detection dictionaries
    
    Returns:
        Dictionary with class counts
    """
    summary = {}
    for detection in detections:
        class_name = detection.get('class', 'Unknown')
        summary[class_name] = summary.get(class_name, 0) + 1
    return summary


class StreamlitLogger:
    """Custom logger for Streamlit apps"""
    
    def __init__(self, container):
        """
        Initialize Streamlit logger
        
        Args:
            container: Streamlit container for log output
        """
        self.container = container
        self.logs = []
    
    def info(self, message: str):
        """Log info message"""
        self.logs.append(f"ℹ️ {message}")
        self._update_display()
    
    def success(self, message: str):
        """Log success message"""
        self.logs.append(f"✅ {message}")
        self._update_display()
    
    def warning(self, message: str):
        """Log warning message"""
        self.logs.append(f"⚠️ {message}")
        self._update_display()
    
    def error(self, message: str):
        """Log error message"""
        self.logs.append(f"❌ {message}")
        self._update_display()
    
    def _update_display(self):
        """Update the display with all logs"""
        with self.container:
            for log in self.logs[-10:]:  # Show last 10 logs
                st.text(log)
    
    def clear(self):
        """Clear all logs"""
        self.logs = []
        self.container.empty()
