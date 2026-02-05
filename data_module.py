"""
Indus AI - PPE Detection System
Data Module: Roboflow Dataset Integration
"""

import os
import logging
import yaml
from pathlib import Path
from typing import Optional, Tuple
from roboflow import Roboflow
from config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RoboflowDataManager:
    """Manager class for Roboflow dataset operations"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Roboflow Data Manager
        
        Args:
            api_key: Roboflow API key (optional, will use config if not provided)
        """
        self.api_key = api_key or Config.ROBOFLOW_API_KEY
        if not self.api_key:
            raise ValueError("Roboflow API key is required")
        
        self.rf = Roboflow(api_key=self.api_key)
        logger.info("Roboflow Data Manager initialized")
    
    def download_dataset(
        self,
        project_id: str,
        version: int,
        format: str = "yolov11",
        location: Optional[str] = None
    ) -> Tuple[str, dict]:
        """
        Download dataset from Roboflow
        
        Args:
            project_id: Roboflow project ID
            version: Dataset version number
            format: Dataset format (default: yolov11)
            location: Download location (optional)
        
        Returns:
            Tuple of (dataset_path, dataset_info)
        """
        try:
            logger.info(f"Connecting to Roboflow workspace...")
            workspace = self.rf.workspace()
            logger.info(f"Workspace connected. Loading project: {project_id}")
            project = workspace.project(project_id)
            logger.info(f"Project loaded successfully")
            
            # Try yolov11 format first, fallback to yolov8 if not available
            formats_to_try = [format, "yolov8", "yolov5"]
            dataset = None
            actual_format = format
            
            for fmt in formats_to_try:
                try:
                    logger.info(f"Attempting to download version {version} in {fmt} format...")
                    dataset = project.version(version).download(
                        model_format=fmt,
                        location=location or str(Config.DATASETS_DIR)
                    )
                    actual_format = fmt
                    logger.info(f"Successfully downloaded in {fmt} format")
                    break
                except Exception as e:
                    logger.warning(f"Failed to download in {fmt} format: {str(e)}")
                    continue
            
            if dataset is None:
                raise Exception(f"Failed to download dataset in any supported format")
            
            # Get dataset information
            dataset_info = {
                "project_id": project_id,
                "version": version,
                "format": actual_format,
                "location": dataset.location,
                "name": dataset.name if hasattr(dataset, 'name') else project_id
            }
            
            logger.info(f"Dataset downloaded successfully to: {dataset.location}")
            logger.info(f"Dataset format: {actual_format}")
            return dataset.location, dataset_info
            
        except Exception as e:
            logger.error(f"Error downloading dataset: {str(e)}")
            logger.error(f"Make sure:")
            logger.error(f"1. Your API key is correct: {self.api_key[:10]}...")
            logger.error(f"2. Project '{project_id}' exists in your Roboflow workspace")
            logger.error(f"3. You have access to the project")
            logger.error(f"4. Your internet connection is working")
            raise
    
    def get_dataset_yaml_path(self, dataset_path: str) -> Optional[str]:
        """
        Get the path to the data.yaml file
        
        Args:
            dataset_path: Path to the downloaded dataset
        
        Returns:
            Path to data.yaml file or None if not found
        """
        dataset_path = Path(dataset_path)
        
        # Try multiple possible locations and names
        possible_paths = [
            dataset_path / "data.yaml",
            dataset_path / "data.yml",
            dataset_path / "dataset.yaml",
            dataset_path / "dataset.yml",
        ]
        
        # Also check in parent directory
        if dataset_path.name and dataset_path.parent.exists():
            possible_paths.extend([
                dataset_path.parent / "data.yaml",
                dataset_path.parent / "data.yml",
            ])
        
        for yaml_path in possible_paths:
            if yaml_path.exists():
                logger.info(f"Found data.yaml at: {yaml_path}")
                return str(yaml_path)
        
        # List the directory contents to help debug
        logger.error(f"data.yaml not found. Dataset directory: {dataset_path}")
        if dataset_path.exists():
            logger.error(f"Directory contents: {list(dataset_path.iterdir())}")
        
        return None
    
    def validate_dataset(self, dataset_path: str) -> bool:
        """
        Validate dataset structure
        
        Args:
            dataset_path: Path to the dataset
        
        Returns:
            True if valid, False otherwise
        """
        dataset_path = Path(dataset_path)
        
        # Check for data.yaml
        yaml_path = dataset_path / "data.yaml"
        if not yaml_path.exists():
            logger.error("data.yaml not found")
            return False
        
        # Check for train and valid directories
        train_dir = dataset_path / "train"
        valid_dir = dataset_path / "valid"
        
        if not train_dir.exists():
            logger.error("train directory not found")
            return False
        
        if not valid_dir.exists():
            logger.warning("valid directory not found")
        
        # Check for images
        train_images = list(train_dir.glob("images/*.jpg")) + list(train_dir.glob("images/*.png"))
        if not train_images:
            logger.error("No training images found")
            return False
        
        logger.info(f"Dataset validation passed: {len(train_images)} training images found")
        return True
    
    def get_dataset_statistics(self, dataset_path: str) -> dict:
        """
        Get statistics about the dataset
        
        Args:
            dataset_path: Path to the dataset
        
        Returns:
            Dictionary with dataset statistics
        """
        dataset_path = Path(dataset_path)
        stats = {
            "train_images": 0,
            "valid_images": 0,
            "test_images": 0,
            "train_labels": 0,
            "valid_labels": 0,
            "test_labels": 0
        }
        
        # Count train images and labels
        train_dir = dataset_path / "train"
        if train_dir.exists():
            stats["train_images"] = len(list(train_dir.glob("images/*.jpg")) + list(train_dir.glob("images/*.png")))
            stats["train_labels"] = len(list(train_dir.glob("labels/*.txt")))
        
        # Count valid images and labels
        valid_dir = dataset_path / "valid"
        if valid_dir.exists():
            stats["valid_images"] = len(list(valid_dir.glob("images/*.jpg")) + list(valid_dir.glob("images/*.png")))
            stats["valid_labels"] = len(list(valid_dir.glob("labels/*.txt")))
        
        # Count test images and labels (if exists)
        test_dir = dataset_path / "test"
        if test_dir.exists():
            stats["test_images"] = len(list(test_dir.glob("images/*.jpg")) + list(test_dir.glob("images/*.png")))
            stats["test_labels"] = len(list(test_dir.glob("labels/*.txt")))
        
        return stats
    
    def create_data_yaml(self, dataset_path: str, classes: list = None) -> str:
        """
        Create a data.yaml file if it doesn't exist
        
        Args:
            dataset_path: Path to the dataset
            classes: List of class names (uses Config.PPE_CLASSES if not provided)
        
        Returns:
            Path to created data.yaml file
        """
        import yaml
        
        dataset_path = Path(dataset_path)
        yaml_path = dataset_path / "data.yaml"
        
        if yaml_path.exists():
            logger.info(f"data.yaml already exists at {yaml_path}")
            return str(yaml_path)
        
        # Use provided classes or default PPE classes
        if classes is None:
            classes = Config.PPE_CLASSES
        
        # Create data.yaml content
        data_config = {
            'path': str(dataset_path.absolute()),
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images' if (dataset_path / 'test').exists() else None,
            'nc': len(classes),
            'names': classes
        }
        
        # Remove None values
        data_config = {k: v for k, v in data_config.items() if v is not None}
        
        # Write to file
        with open(yaml_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
        
        logger.info(f"Created data.yaml at {yaml_path}")
        return str(yaml_path)


def download_ppe_dataset(
    api_key: str,
    project_id: str = "pharma",
    version: int = 1
) -> Tuple[str, dict]:
    """
    Convenience function to download PPE dataset
    
    Args:
        api_key: Roboflow API key
        project_id: Project ID (default: pharma)
        version: Dataset version (default: 1)
    
    Returns:
        Tuple of (dataset_path, dataset_info)
    """
    manager = RoboflowDataManager(api_key)
    dataset_path, dataset_info = manager.download_dataset(project_id, version)
    
    # Validate the dataset
    if manager.validate_dataset(dataset_path):
        stats = manager.get_dataset_statistics(dataset_path)
        dataset_info["statistics"] = stats
        logger.info(f"Dataset statistics: {stats}")
    
    return dataset_path, dataset_info


if __name__ == "__main__":
    # Test the data module
    from config import Config
    
    if Config.ROBOFLOW_API_KEY:
        try:
            dataset_path, info = download_ppe_dataset(
                Config.ROBOFLOW_API_KEY,
                Config.ROBOFLOW_PROJECT_ID,
                Config.ROBOFLOW_VERSION
            )
            print(f"Dataset downloaded to: {dataset_path}")
            print(f"Dataset info: {info}")
        except Exception as e:
            print(f"Error: {e}")
    else:
        print("Please set ROBOFLOW_API_KEY in .env file")
