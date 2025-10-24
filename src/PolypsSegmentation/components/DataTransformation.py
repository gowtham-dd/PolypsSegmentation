# src/PolypsSegmentation/components/data_transformation.py

import os
import shutil
import random
import cv2
import numpy as np
from tqdm import tqdm
from pathlib import Path
from PolypsSegmentation.entity.config_entity import DataTransformationConfig
from PolypsSegmentation import logger

class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config
        self.image_files = []

    def is_transformation_completed(self) -> bool:
        """Check if data transformation has already been completed"""
        try:
            required_dirs = [
                self.config.train_images_dir,
                self.config.val_images_dir, 
                self.config.test_images_dir,
                self.config.train_labels_dir,
                self.config.val_labels_dir,
                self.config.test_labels_dir
            ]
            
            # Check if all required directories exist and have content
            all_dirs_exist = all(dir_path.exists() and any(dir_path.iterdir()) for dir_path in required_dirs)
            
            # Check if YAML config exists
            yaml_exists = self.config.yaml_config_file.exists()
            
            if all_dirs_exist and yaml_exists:
                logger.info(" Data transformation already completed successfully. Skipping...")
                return True
            else:
                logger.info(" Transformation artifacts not found. Starting transformation...")
                return False
                
        except Exception as e:
            logger.error(f" Error checking transformation status: {e}")
            return False

    def create_directory_structure(self):
        """Create the required directory structure for YOLO format"""
        logger.info(" Creating directory structure for YOLO format...")
        
        directories = [
            self.config.train_images_dir,
            self.config.val_images_dir,
            self.config.test_images_dir,
            self.config.train_labels_dir, 
            self.config.val_labels_dir,
            self.config.test_labels_dir
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            logger.info(f" Created directory: {directory}")

    def collect_image_files(self):
        """Collect all image files from the data path"""
        logger.info(" Collecting image files...")
        
        # Assuming the structure is: artifacts/data_ingestion/data/images and artifacts/data_ingestion/data/masks
        image_dir = self.config.data_path / "images"
        mask_dir = self.config.data_path / "masks"
        
        if not image_dir.exists():
            raise Exception(f"Image directory not found: {image_dir}")
        if not mask_dir.exists():
            raise Exception(f"Mask directory not found: {mask_dir}")
            
        self.image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        logger.info(f" Found {len(self.image_files)} image files")

    def split_data(self):
        """Split data into train, validation, and test sets"""
        logger.info(" Splitting data into train, val, test sets...")
        
        random.seed(self.config.random_state)
        random.shuffle(self.image_files)
        
        total = len(self.image_files)
        train_end = int(total * self.config.train_ratio)
        val_end = train_end + int(total * self.config.val_ratio)
        
        train_files = self.image_files[:train_end]
        val_files = self.image_files[train_end:val_end]
        test_files = self.image_files[val_end:]
        
        logger.info(f" Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")
        return train_files, val_files, test_files

    def copy_pair(self, files, split_name, images_dir, masks_dir):
        """Copy paired image and mask files to destination directories"""
        logger.info(f" Copying {split_name} files...")
        
        for f in tqdm(files, desc=f"Copying {split_name}"):
            src_img = self.config.data_path / "images" / f
            src_mask = self.config.data_path / "masks" / f.replace('.jpg', '.png').replace('.jpeg', '.png')
            
            dst_img = images_dir / f
            dst_mask = masks_dir / src_mask.name
            
            # Copy only if both image and mask exist
            if src_img.exists() and src_mask.exists():
                shutil.copy2(src_img, dst_img)
                shutil.copy2(src_mask, dst_mask)

    def mask_to_yolo_label(self, mask_path, label_path, img_width, img_height):
        """Convert mask to YOLO segmentation format"""
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            logger.warning(f" Could not read mask: {mask_path}")
            return False
        
        # Threshold mask
        _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        with open(label_path, 'w') as f:
            objects_found = 0
            for contour in contours:
                # Filter small contours
                area = cv2.contourArea(contour)
                if area < self.config.min_contour_area:
                    continue
                    
                # Simplify contour (reduce points)
                epsilon = 0.002 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                if len(approx) < 3:  # Need at least 3 points
                    continue
                    
                # Normalize coordinates
                normalized_coords = []
                for point in approx:
                    x = point[0][0] / img_width
                    y = point[0][1] / img_height
                    
                    # Clip to [0, 1]
                    x = max(0, min(1, x))
                    y = max(0, min(1, y))
                    
                    normalized_coords.extend([x, y])
                
                if normalized_coords:
                    # Write in YOLO format
                    line = "0 " + " ".join([f"{coord:.6f}" for coord in normalized_coords])
                    f.write(line + "\n")
                    objects_found += 1
        
        if objects_found == 0:
            logger.warning(f" No objects found in mask: {mask_path}")
            # Create a dummy small object to avoid empty labels
            with open(label_path, 'w') as f:
                f.write("0 0.01 0.01 0.02 0.01 0.02 0.02 0.01 0.02\n")
        
        return True

    def convert_all_masks_to_yolo(self):
        """Convert all masks to YOLO label format"""
        logger.info(" Converting masks to YOLO labels...")
        
        splits = {
            "train": (self.config.train_images_dir, self.config.train_labels_dir),
            "val": (self.config.val_images_dir, self.config.val_labels_dir),
            "test": (self.config.test_images_dir, self.config.test_labels_dir)
        }
        
        for split_name, (images_dir, labels_dir) in splits.items():
            logger.info(f" Converting {split_name} set masks...")
            
            image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            converted = 0
            
            for img_file in tqdm(image_files, desc=f"Converting {split_name}"):
                img_path = images_dir / img_file
                mask_file = img_file.replace('.jpg', '.png').replace('.jpeg', '.png')
                mask_path = self.config.data_path / "masks" / mask_file
                label_file = img_file.rsplit('.', 1)[0] + '.txt'
                label_path = labels_dir / label_file
                
                if mask_path.exists():
                    # Get image dimensions
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        h, w = img.shape[:2]
                        if self.mask_to_yolo_label(mask_path, label_path, w, h):
                            converted += 1
            
            logger.info(f" Converted {converted}/{len(image_files)} masks for {split_name}")

    def create_yaml_config(self):
        """Create YAML configuration file for YOLO"""
        logger.info(" Creating YAML configuration file...")
        
        # Use relative paths from output_dir
        train_rel = self.config.train_images_dir.relative_to(self.config.output_dir)
        val_rel = self.config.val_images_dir.relative_to(self.config.output_dir)
        test_rel = self.config.test_images_dir.relative_to(self.config.output_dir)
        
        yaml_content = f"""path: {self.config.output_dir}
train: {train_rel}
val: {val_rel}
test: {test_rel}

nc: 1
names: ['polyp']
"""
        
        with open(self.config.yaml_config_file, "w") as f:
            f.write(yaml_content)
        
        logger.info(f" YAML config created: {self.config.yaml_config_file}")

    def transform(self):
        """Perform complete data transformation pipeline only if not already completed"""
        try:
            # Check if transformation is already completed
            if self.is_transformation_completed():
                return {
                    'status': 'skipped',
                    'message': 'Data transformation already completed'
                }
            
            logger.info(" Starting Data Transformation Pipeline...")
            
            # Step 1: Create directory structure
            self.create_directory_structure()
            
            # Step 2: Collect image files
            self.collect_image_files()
            
            # Step 3: Split data
            train_files, val_files, test_files = self.split_data()
            
            # Step 4: Copy files to respective directories
            # Create temporary mask directories for copying
            temp_train_masks = self.config.train_images_dir.parent / "masks"
            temp_val_masks = self.config.val_images_dir.parent / "masks"
            temp_test_masks = self.config.test_images_dir.parent / "masks"
            
            temp_train_masks.mkdir(parents=True, exist_ok=True)
            temp_val_masks.mkdir(parents=True, exist_ok=True)
            temp_test_masks.mkdir(parents=True, exist_ok=True)
            
            self.copy_pair(train_files, "train", self.config.train_images_dir, temp_train_masks)
            self.copy_pair(val_files, "val", self.config.val_images_dir, temp_val_masks)
            self.copy_pair(test_files, "test", self.config.test_images_dir, temp_test_masks)
            
            # Step 5: Convert masks to YOLO labels
            self.convert_all_masks_to_yolo()
            
            # Step 6: Create YAML config
            self.create_yaml_config()
            
            logger.info(" Data Transformation completed successfully!")
            
            return {
                'status': 'completed',
                'train_count': len(train_files),
                'val_count': len(val_files), 
                'test_count': len(test_files),
                'output_dir': str(self.config.output_dir)
            }
            
        except Exception as e:
            logger.error(f" Data transformation failed: {e}")
            raise e