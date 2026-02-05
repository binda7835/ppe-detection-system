"""
Indus AI - PPE Detection System
Training Module: YOLO Model Training
"""

import os
import logging
import time
from pathlib import Path
from typing import Optional, Callable, Dict, Any
from ultralytics import YOLO
from config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingCallback:
    """Callback class for tracking training progress"""
    
    def __init__(self, total_epochs: int, progress_callback: Optional[Callable] = None):
        """
        Initialize training callback
        
        Args:
            total_epochs: Total number of epochs
            progress_callback: Optional callback function for progress updates
        """
        self.total_epochs = total_epochs
        self.progress_callback = progress_callback
        self.current_epoch = 0
        self.metrics = {}
    
    def on_train_epoch_end(self, trainer):
        """Called at the end of each training epoch"""
        self.current_epoch = trainer.epoch + 1
        progress = (self.current_epoch / self.total_epochs) * 100
        
        # Extract metrics
        if hasattr(trainer, 'metrics'):
            self.metrics = {
                'epoch': self.current_epoch,
                'loss': trainer.loss.item() if hasattr(trainer, 'loss') else 0,
                'progress': progress
            }
        
        logger.info(f"Epoch {self.current_epoch}/{self.total_epochs} completed ({progress:.1f}%)")
        
        if self.progress_callback:
            self.progress_callback(progress, self.current_epoch, self.metrics)


class PPEModelTrainer:
    """Manager class for PPE model training"""
    
    def __init__(self, base_model: str = "yolo11n.pt"):
        """
        Initialize PPE Model Trainer
        
        Args:
            base_model: Base YOLO model to fine-tune (default: yolo11n.pt)
        """
        self.base_model = base_model
        self.model = None
        self.training_results = None
        logger.info(f"PPE Model Trainer initialized with base model: {base_model}")
    
    def load_model(self):
        """Load the base YOLO model"""
        try:
            logger.info(f"Loading base model: {self.base_model}")
            self.model = YOLO(self.base_model)
            logger.info("Base model loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            return False
    
    def train(
        self,
        data_yaml_path: str,
        epochs: int = 100,
        batch_size: int = 16,
        img_size: int = 640,
        device: str = None,
        project: Optional[str] = None,
        name: str = "train",
        patience: int = 50,
        save: bool = True,
        pretrained: bool = True,
        optimizer: str = "auto",
        verbose: bool = True,
        progress_callback: Optional[Callable] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Train the PPE detection model
        
        Args:
            data_yaml_path: Path to the data.yaml file
            epochs: Number of training epochs
            batch_size: Batch size for training
            img_size: Image size for training
            device: Device to use ('0' for GPU, 'cpu' for CPU)
            project: Project directory for saving results
            name: Run name
            patience: Early stopping patience
            save: Save model checkpoints
            pretrained: Use pretrained weights
            optimizer: Optimizer to use
            verbose: Verbose output
            progress_callback: Optional callback for progress updates
            **kwargs: Additional training arguments
        
        Returns:
            Dictionary with training results
        """
        if self.model is None:
            if not self.load_model():
                raise RuntimeError("Failed to load base model")
        
        # Set project directory
        if project is None:
            project = str(Config.RUNS_DIR)
        
        # Auto-detect device if not specified
        if device is None:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
            logger.info(f"Auto-detected device: {device}")
        
        # Validate device availability
        if device != "cpu":
            import torch
            if not torch.cuda.is_available():
                logger.warning("CUDA not available. Falling back to CPU.")
                device = "cpu"
        
        try:
            logger.info("=" * 50)
            logger.info("Starting PPE Model Training")
            logger.info("=" * 50)
            logger.info(f"Data config: {data_yaml_path}")
            logger.info(f"Epochs: {epochs}")
            logger.info(f"Batch size: {batch_size}")
            logger.info(f"Image size: {img_size}")
            logger.info(f"Device: {device}")
            logger.info("=" * 50)
            
            start_time = time.time()
            
            # Train the model
            results = self.model.train(
                data=data_yaml_path,
                epochs=epochs,
                batch=batch_size,
                imgsz=img_size,
                device=device,
                project=project,
                name=name,
                patience=patience,
                save=save,
                pretrained=pretrained,
                optimizer=optimizer,
                verbose=verbose,
                **kwargs
            )
            
            training_time = time.time() - start_time
            
            self.training_results = {
                'success': True,
                'results': results,
                'training_time': training_time,
                'epochs': epochs,
                'best_model_path': str(Path(project) / name / "weights" / "best.pt"),
                'last_model_path': str(Path(project) / name / "weights" / "last.pt")
            }
            
            logger.info("=" * 50)
            logger.info("Training completed successfully!")
            logger.info(f"Training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
            logger.info(f"Best model saved at: {self.training_results['best_model_path']}")
            logger.info("=" * 50)
            
            return self.training_results
            
        except Exception as e:
            logger.error(f"Error during training: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def validate(self, data_yaml_path: str, model_path: Optional[str] = None):
        """
        Validate the trained model
        
        Args:
            data_yaml_path: Path to the data.yaml file
            model_path: Path to the model (uses last trained if not provided)
        
        Returns:
            Validation results
        """
        if model_path:
            model = YOLO(model_path)
        elif self.training_results and 'best_model_path' in self.training_results:
            model = YOLO(self.training_results['best_model_path'])
        else:
            logger.error("No model available for validation")
            return None
        
        try:
            logger.info("Running model validation...")
            results = model.val(data=data_yaml_path)
            logger.info("Validation completed successfully")
            return results
        except Exception as e:
            logger.error(f"Error during validation: {str(e)}")
            return None
    
    def export_model(
        self,
        model_path: str,
        format: str = "onnx",
        **kwargs
    ) -> Optional[str]:
        """
        Export the trained model to different formats
        
        Args:
            model_path: Path to the model
            format: Export format (onnx, torchscript, etc.)
            **kwargs: Additional export arguments
        
        Returns:
            Path to exported model or None if failed
        """
        try:
            logger.info(f"Exporting model to {format} format...")
            model = YOLO(model_path)
            export_path = model.export(format=format, **kwargs)
            logger.info(f"Model exported successfully to: {export_path}")
            return export_path
        except Exception as e:
            logger.error(f"Error during model export: {str(e)}")
            return None


def train_ppe_model(
    data_yaml_path: str,
    base_model: str = "yolo11n.pt",
    epochs: int = 100,
    batch_size: int = 16,
    img_size: int = 640,
    progress_callback: Optional[Callable] = None
) -> Dict[str, Any]:
    """
    Convenience function to train PPE detection model
    
    Args:
        data_yaml_path: Path to the data.yaml file
        base_model: Base YOLO model
        epochs: Number of epochs
        batch_size: Batch size
        img_size: Image size
        progress_callback: Optional progress callback
    
    Returns:
        Training results dictionary
    """
    trainer = PPEModelTrainer(base_model)
    results = trainer.train(
        data_yaml_path=data_yaml_path,
        epochs=epochs,
        batch_size=batch_size,
        img_size=img_size,
        progress_callback=progress_callback,
        name="ppe_detection"
    )
    
    return results


if __name__ == "__main__":
    # Test the training module
    from config import Config
    
    # Example usage
    data_yaml = Config.DATASETS_DIR / "pharma" / "data.yaml"
    
    if data_yaml.exists():
        results = train_ppe_model(
            data_yaml_path=str(data_yaml),
            epochs=2,  # Small number for testing
            batch_size=8
        )
        print(f"Training results: {results}")
    else:
        print(f"Dataset not found at {data_yaml}")
        print("Please download the dataset first using data_module.py")
