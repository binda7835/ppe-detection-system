"""
Indus AI - PPE Detection System
Configuration Module
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """System configuration class"""
    
    # Project Paths
    BASE_DIR = Path(__file__).parent
    DATASETS_DIR = BASE_DIR / "datasets"
    RUNS_DIR = BASE_DIR / "runs"
    MODELS_DIR = BASE_DIR / "models"
    LOGS_DIR = BASE_DIR / "logs"
    
    # Roboflow Configuration
    ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "")
    ROBOFLOW_PROJECT_ID = os.getenv("ROBOFLOW_PROJECT_ID", "pharma-wkz6z-un29t")
    ROBOFLOW_VERSION = int(os.getenv("ROBOFLOW_VERSION", "1"))
    
    # Model Configuration
    BASE_MODEL = os.getenv("MODEL_NAME", "yolo11n.pt")
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
    IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.45"))
    
    # Training Configuration
    EPOCHS = int(os.getenv("EPOCHS", "100"))
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
    IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "640"))
    
    # PPE Classes (must match trained model indices)
    # Index mapping: 0=Head Cover, 2=Gloves, 4=Shoe Cover, 5=Labcoat
    PPE_CLASSES = [
        "Head Cover",   # 0
        "",             # 1 (not used)
        "Gloves",       # 2
        "",             # 3 (not used)
        "Shoe Cover",   # 4
        "Labcoat"       # 5
    ]
    
    # Streamlit Configuration
    PAGE_TITLE = "Indus AI - PPE Detection System"
    PAGE_ICON = "🦺"
    LAYOUT = "wide"
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories if they don't exist"""
        for directory in [cls.DATASETS_DIR, cls.RUNS_DIR, cls.MODELS_DIR, cls.LOGS_DIR]:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_trained_model_path(cls):
        """Get the path to the trained model"""
        # Priority 1: Check in root directory (most common location)
        root_best = cls.BASE_DIR / "best.pt"
        if root_best.exists():
            return str(root_best)
        
        # Priority 2: Check in runs directory for latest training
        train_dirs = sorted(cls.RUNS_DIR.glob("detect/train*"), reverse=True)
        if train_dirs:
            best_pt = train_dirs[0] / "weights" / "best.pt"
            if best_pt.exists():
                return str(best_pt)
        
        # Priority 3: Check in models directory
        best_pt = cls.MODELS_DIR / "best.pt"
        if best_pt.exists():
            return str(best_pt)
        
        return None

# Create directories on import
Config.create_directories()
