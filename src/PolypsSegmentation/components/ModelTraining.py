# src/PolypsSegmentation/components/model_trainer.py

import os
import shutil
from pathlib import Path
from ultralytics import YOLO
from PolypsSegmentation.entity.config_entity import ModelTrainerConfig
from PolypsSegmentation import logger

class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config
        self.model = None

    def _check_model_exists(self) -> bool:
        """Check if model already exists in artifacts/model_training"""
        return self.config.trained_model_path.exists()

    def _clear_previous_training(self):
        """Clear previous training runs if they exist"""
        runs_dir = Path("runs")
        if runs_dir.exists():
            logger.info(" Clearing previous training runs...")
            shutil.rmtree(runs_dir)
            logger.info(" Previous training runs cleared")

    def initialize_model(self):
        """Initialize YOLO model"""
        try:
            logger.info(f" Initializing YOLO model: {self.config.model_name}")
            
            # Load pre-trained YOLO model
            self.model = YOLO(f"{self.config.model_name}-seg.pt")
            
            logger.info(f" YOLO model {self.config.model_name} initialized successfully!")
            return self.model
            
        except Exception as e:
            logger.error(f" Model initialization failed: {e}")
            raise e

    def train_model(self):
        """Train the YOLO segmentation model"""
        try:
            logger.info(" Starting YOLO model training...")
            
            # Train the model with configured parameters
            results = self.model.train(
                data=str(self.config.data_yaml_path),
                epochs=self.config.epochs,
                imgsz=self.config.imgsz,
                batch=self.config.batch,
                device=self.config.device,
                patience=self.config.patience,
                lr0=self.config.lr0,
                weight_decay=self.config.weight_decay,
                warmup_epochs=self.config.warmup_epochs,
                box=self.config.box,
                cls=self.config.cls,
                dfl=self.config.dfl,
                save=True,
                val=True,
                degrees=self.config.degrees,
                translate=self.config.translate,
                scale=self.config.scale,
                shear=self.config.shear,
                flipud=self.config.flipud,
                fliplr=self.config.fliplr,
                mosaic=self.config.mosaic,
                mixup=self.config.mixup
            )
            
            logger.info(" Model training completed successfully!")
            return results
            
        except Exception as e:
            logger.error(f" Model training failed: {e}")
            raise e

    def save_best_model(self):
        """Save the best trained model from runs directory"""
        try:
            logger.info(" Saving best trained model...")
            
            # Find the best model from training runs
            runs_segment_dir = Path("runs") / "segment"
            if runs_segment_dir.exists():
                # Get the latest training run
                train_dirs = [d for d in runs_segment_dir.iterdir() if d.is_dir() and d.name.startswith("train")]
                if train_dirs:
                    latest_train = max(train_dirs, key=lambda x: x.stat().st_mtime)
                    best_model_path = latest_train / "weights" / "best.pt"
                    
                    if best_model_path.exists():
                        # Create model directory if it doesn't exist
                        self.config.model_dir.mkdir(parents=True, exist_ok=True)
                        
                        # Copy best model to artifacts
                        shutil.copy2(best_model_path, self.config.trained_model_path)
                        logger.info(f" Best model saved: {self.config.trained_model_path}")
                        
                        # Also save the path to the latest best model in runs
                        runs_best_model_path = runs_segment_dir / "best_model.txt"
                        with open(runs_best_model_path, 'w') as f:
                            f.write(f"Best model location: {best_model_path}\n")
                            f.write(f"Copied to: {self.config.trained_model_path}\n")
                        
                        return str(best_model_path)
                    else:
                        logger.warning(" Best model not found in training runs")
                        return None
                else:
                    logger.warning(" No training directories found in runs/segment")
                    return None
            else:
                logger.warning(" runs/segment directory not found")
                return None
                
        except Exception as e:
            logger.error(f" Failed to save best model: {e}")
            raise e

    def save_training_info(self, best_model_path: str = None):
        """Save training configuration and information"""
        try:
            logger.info(" Saving training information...")
            
            info_file = self.config.root_dir / "training_info.txt"
            with open(info_file, 'w') as f:
                f.write("=== YOLO MODEL TRAINING INFORMATION ===\n")
                f.write(f"Model Name: {self.config.model_name}\n")
                f.write(f"Epochs: {self.config.epochs}\n")
                f.write(f"Image Size: {self.config.imgsz}\n")
                f.write(f"Batch Size: {self.config.batch}\n")
                f.write(f"Device: {self.config.device}\n")
                f.write(f"Learning Rate: {self.config.lr0}\n")
                f.write(f"Patience: {self.config.patience}\n")
                f.write(f"Data YAML: {self.config.data_yaml_path}\n")
                f.write(f"Best Model (Runs): {best_model_path}\n")
                f.write(f"Saved Model: {self.config.trained_model_path}\n")
            
            logger.info(f" Training information saved: {info_file}")
            
        except Exception as e:
            logger.error(f" Failed to save training information: {e}")
            raise e

    def train(self):
        """Complete model training pipeline (only training, no evaluation)"""
        try:
            # Check if model already exists
            if self._check_model_exists():
                logger.info(" Model already exists in artifacts/model_training. Skipping training.")
                return {
                    'status': 'skipped',
                    'message': 'Model already exists',
                    'model_path': str(self.config.trained_model_path)
                }
            
            logger.info(" Starting Model Training Pipeline...")
            
            # Step 1: Clear previous training runs
            self._clear_previous_training()
            
            # Step 2: Initialize model
            self.initialize_model()
            
            # Step 3: Train model
            training_results = self.train_model()
            
            # Step 4: Save best model
            best_model_path = self.save_best_model()
            
            # Step 5: Save training information
            self.save_training_info(best_model_path)
            
            logger.info(" Model Training completed successfully!")
            
            return {
                'status': 'completed',
                'message': 'Model trained and saved successfully',
                'model_path': str(self.config.trained_model_path),
                'best_model_path': best_model_path,
                'epochs': self.config.epochs,
                'model_name': self.config.model_name
            }
            
        except Exception as e:
            logger.error(f" Model training pipeline failed: {e}")
            raise e