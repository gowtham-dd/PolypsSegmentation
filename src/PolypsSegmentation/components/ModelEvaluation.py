# src/PolypsSegmentation/components/model_evaluation.py

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import cv2
from PolypsSegmentation.entity.config_entity import ModelEvaluationConfig
from PolypsSegmentation import logger

class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config
        self.model = None
        self.metrics = {}

    def load_model(self):
        """Load trained YOLO model"""
        try:
            logger.info(" Loading trained YOLO model...")
            
            if not self.config.model_path.exists():
                raise FileNotFoundError(f"Model not found at {self.config.model_path}")
            
            self.model = YOLO(self.config.model_path)
            logger.info(f" Model loaded successfully: {self.config.model_path}")
            
        except Exception as e:
            logger.error(f" Failed to load model: {e}")
            raise e

    def validate_with_builtin_method(self):
        """Use YOLO's built-in validation for accurate metrics"""
        try:
            logger.info(" Running YOLO built-in validation...")
            
            # Use YOLO's built-in validation method
            results = self.model.val(
                data=str(self.config.data_yaml_path),
                split='test',  # Use test split
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                verbose=True
            )
            
            # Extract metrics from results
            metrics = {
                'precision': float(results.box.p),  # Box precision
                'recall': float(results.box.r),     # Box recall
                'map50': float(results.box.map50),  # mAP@0.5
                'map50_95': float(results.box.map), # mAP@0.5:0.95
                'mask_precision': float(results.seg.p) if results.seg else 0.0,
                'mask_recall': float(results.seg.r) if results.seg else 0.0,
                'mask_map50': float(results.seg.map50) if results.seg else 0.0,
                'mask_map50_95': float(results.seg.map) if results.seg else 0.0,
                'total_images': int(results.speed['preprocess']),  # This might not be accurate
                'confidence_threshold': float(self.config.confidence_threshold),
                'iou_threshold': float(self.config.iou_threshold)
            }
            
            logger.info(" Built-in validation completed successfully!")
            return metrics
            
        except Exception as e:
            logger.error(f" Built-in validation failed: {e}")
            raise e

    def debug_prediction_issues(self, sample_size=5):
        """Debug why custom evaluation differs from built-in validation"""
        try:
            logger.info(" Debugging prediction issues...")
            
            test_images = list(self.config.test_images_dir.glob("*.*"))[:sample_size]
            
            for image_path in test_images:
                logger.info(f" Analyzing: {image_path.name}")
                
                # Run prediction
                results = self.model.predict(
                    source=str(image_path),
                    conf=0.25,  # Lower confidence for debugging
                    iou=0.5,
                    verbose=False
                )
                
                if len(results) > 0:
                    result = results[0]
                    logger.info(f"  Detected {len(result.boxes) if result.boxes else 0} objects")
                    if result.boxes:
                        for i, box in enumerate(result.boxes):
                            logger.info(f"    Object {i}: conf={box.conf[0]:.3f}, cls={box.cls[0]}")
                
                # Check corresponding label
                label_path = self.config.test_labels_dir / f"{image_path.stem}.txt"
                if label_path.exists():
                    with open(label_path, 'r') as f:
                        lines = f.readlines()
                        logger.info(f"  Ground truth: {len(lines)} objects")
            
        except Exception as e:
            logger.error(f" Debug failed: {e}")

    def evaluate_with_builtin_and_custom(self):
        """Run both built-in and custom evaluation for comparison"""
        try:
            logger.info(" Running comprehensive evaluation...")
            
            # Method 1: Built-in YOLO validation (most reliable)
            builtin_metrics = self.validate_with_builtin_method()
            
            # Method 2: Debug custom evaluation issues
            self.debug_prediction_issues(sample_size=3)
            
            # Use built-in metrics as they are more reliable
            metrics = builtin_metrics
            
            # Add additional information
            test_images = list(self.config.test_images_dir.glob("*.*"))
            metrics['total_images'] = len(test_images)
            
            logger.info(" Comprehensive evaluation completed!")
            return metrics
            
        except Exception as e:
            logger.error(f" Comprehensive evaluation failed: {e}")
            raise e

    def save_metrics(self, metrics):
        """Save evaluation metrics to files"""
        try:
            logger.info(" Saving evaluation metrics...")
            
            # Save as CSV
            metrics_df = pd.DataFrame([metrics])
            metrics_df.to_csv(self.config.metric_file_name, index=False)
            logger.info(f" Metrics saved to: {self.config.metric_file_name}")
            
            # Save detailed report as JSON
            detailed_metrics_file = self.config.metric_file_name.with_suffix('.json')
            with open(detailed_metrics_file, 'w') as f:
                json.dump(metrics, f, indent=4)
            logger.info(f" Detailed metrics saved to: {detailed_metrics_file}")
            
        except Exception as e:
            logger.error(f" Failed to save metrics: {e}")
            raise e

    def print_evaluation_summary(self, metrics):
        """Print comprehensive evaluation summary"""
        try:
            logger.info("\n" + "="*70)
            logger.info("           YOLO SEGMENTATION EVALUATION SUMMARY")
            logger.info("="*70)
            logger.info(f" Test Images: {metrics.get('total_images', 'N/A')}")
            logger.info(f" Confidence Threshold: {metrics.get('confidence_threshold', 'N/A')}")
            logger.info(f" IoU Threshold: {metrics.get('iou_threshold', 'N/A')}")
            logger.info("\n BOUNDING BOX METRICS:")
            logger.info(f" Precision:  {metrics.get('precision', 0):.4f} ({metrics.get('precision', 0)*100:.2f}%)")
            logger.info(f" Recall:     {metrics.get('recall', 0):.4f} ({metrics.get('recall', 0)*100:.2f}%)")
            logger.info(f" mAP@0.5:    {metrics.get('map50', 0):.4f} ({metrics.get('map50', 0)*100:.2f}%)")
            logger.info(f" mAP@0.5:0.95: {metrics.get('map50_95', 0):.4f} ({metrics.get('map50_95', 0)*100:.2f}%)")
            
            if 'mask_precision' in metrics:
                logger.info("\n MASK SEGMENTATION METRICS:")
                logger.info(f" Precision:  {metrics.get('mask_precision', 0):.4f} ({metrics.get('mask_precision', 0)*100:.2f}%)")
                logger.info(f" Recall:     {metrics.get('mask_recall', 0):.4f} ({metrics.get('mask_recall', 0)*100:.2f}%)")
                logger.info(f" mAP@0.5:    {metrics.get('mask_map50', 0):.4f} ({metrics.get('mask_map50', 0)*100:.2f}%)")
                logger.info(f" mAP@0.5:0.95: {metrics.get('mask_map50_95', 0):.4f} ({metrics.get('mask_map50_95', 0)*100:.2f}%)")
            
            logger.info("="*70)
            
        except Exception as e:
            logger.error(f" Failed to print evaluation summary: {e}")
            raise e

    def evaluate(self):
        """Complete model evaluation pipeline using reliable methods"""
        try:
            # Check if metrics file already exists
            if self.config.metric_file_name.exists():
                logger.info(" Metrics file already exists. Skipping evaluation...")
                # Load existing metrics for reporting
                try:
                    with open(self.config.metric_file_name.with_suffix('.json'), 'r') as f:
                        existing_metrics = json.load(f)
                    self.print_evaluation_summary(existing_metrics)
                except:
                    pass
                
                return {
                    'status': 'skipped',
                    'message': 'Evaluation already completed',
                    'metrics_file': str(self.config.metric_file_name)
                }
            
            logger.info(" Starting YOLO Model Evaluation Pipeline...")
            
            # Step 1: Load model
            self.load_model()
            
            # Step 2: Run comprehensive evaluation
            metrics = self.evaluate_with_builtin_and_custom()
            
            # Step 3: Save metrics
            self.save_metrics(metrics)
            
            # Step 4: Print summary
            self.print_evaluation_summary(metrics)
            
            logger.info(" Model Evaluation completed successfully!")
            
            return {
                'status': 'completed',
                'message': 'Evaluation completed successfully',
                'precision': metrics.get('precision', 0),
                'recall': metrics.get('recall', 0),
                'map50': metrics.get('map50', 0),
                'map50_95': metrics.get('map50_95', 0),
                'metrics_file': str(self.config.metric_file_name),
                'test_images': metrics.get('total_images', 0)
            }
            
        except Exception as e:
            logger.error(f" Model evaluation pipeline failed: {e}")
            raise e