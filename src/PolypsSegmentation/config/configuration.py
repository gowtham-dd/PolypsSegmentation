import os
from PolypsSegmentation.utils.common import read_yaml, create_directories
from src.PolypsSegmentation.constant import *
from src.PolypsSegmentation.entity.config_entity import DataIngestionConfig,DataTransformationConfig,ModelTrainerConfig,ModelEvaluationConfig
class ConfigurationManager:
    def __init__(
        self,
        config_filepath = CONFIG_FILE_PATH,
        params_filepath = PARAMS_FILE_PATH,
     ):

        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)
        

        create_directories([self.config.artifacts_root])


    
    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.config.data_ingestion

        create_directories([config.root_dir])

        data_ingestion_config = DataIngestionConfig(
            root_dir=config.root_dir,
            source_URL=config.source_URL,
            local_data_file=config.local_data_file,
            unzip_dir=config.unzip_dir 
        )

        return data_ingestion_config
    

    def get_data_transformation_config(self) -> DataTransformationConfig:
        config = self.config.data_transformation
        params = self.params.data_transformation

        create_directories([Path(config.root_dir)])

        data_transformation_config = DataTransformationConfig(
            root_dir=Path(config.root_dir),
            data_path=Path(config.data_path),
            output_dir=Path(config.output_dir),
            train_images_dir=Path(config.train_images_dir),
            val_images_dir=Path(config.val_images_dir),
            test_images_dir=Path(config.test_images_dir),
            train_labels_dir=Path(config.train_labels_dir),
            val_labels_dir=Path(config.val_labels_dir),
            test_labels_dir=Path(config.test_labels_dir),
            yaml_config_file=Path(config.yaml_config_file),
            train_ratio=float(params.train_ratio),
            val_ratio=float(params.val_ratio),
            test_ratio=float(params.test_ratio),
            random_state=int(params.random_state),
            min_contour_area=int(params.min_contour_area),
        )

        return data_transformation_config
    

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        config = self.config.model_trainer
        params = self.params.YOLO

        create_directories([Path(config.root_dir)])

        model_trainer_config = ModelTrainerConfig(
            root_dir=Path(config.root_dir),
            model_dir=Path(config.model_dir),
            trained_model_path=Path(config.trained_model_path),
            data_yaml_path=Path(config.data_yaml_path),
            model_name=str(params.model_name),
            epochs=int(params.epochs),
            imgsz=int(params.imgsz),
            batch=int(params.batch),
            device=str(params.device),
            patience=int(params.patience),
            lr0=float(params.lr0),
            weight_decay=float(params.weight_decay),
            warmup_epochs=int(params.warmup_epochs),
            box=float(params.box),
            cls=float(params.cls),
            dfl=float(params.dfl),
            degrees=float(params.degrees),
            translate=float(params.translate),
            scale=float(params.scale),
            shear=float(params.shear),
            flipud=float(params.flipud),
            fliplr=float(params.fliplr),
            mosaic=float(params.mosaic),
            mixup=float(params.mixup)
        )

        return model_trainer_config
    

 
    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        config = self.config.model_evaluation
        params = self.params.model_evaluation

        create_directories([Path(config.root_dir)])

        model_evaluation_config = ModelEvaluationConfig(
            root_dir=Path(config.root_dir),
            test_images_dir=Path(config.test_images_dir),
            test_labels_dir=Path(config.test_labels_dir),
            model_path=Path(config.model_path),
            data_yaml_path=Path(config.data_yaml_path),
            metric_file_name=Path(config.metric_file_name),
            confidence_threshold=float(params.confidence_threshold),
            iou_threshold=float(params.iou_threshold)
        )

        return model_evaluation_config
    