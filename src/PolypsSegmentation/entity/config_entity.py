from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir:Path
    source_URL:str
    local_data_file:Path
    unzip_dir:Path




@dataclass(frozen=True)
class DataTransformationConfig:
    root_dir: Path
    data_path: Path
    output_dir: Path
    train_images_dir: Path
    val_images_dir: Path
    test_images_dir: Path
    train_labels_dir: Path
    val_labels_dir: Path
    test_labels_dir: Path
    yaml_config_file: Path
    train_ratio: float
    val_ratio: float
    test_ratio: float
    random_state: int
    min_contour_area: int


# src/PolypsSegmentation/entity/config_entity.py

from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class ModelTrainerConfig:
    root_dir: Path
    model_dir: Path
    trained_model_path: Path
    data_yaml_path: Path
    model_name: str
    epochs: int
    imgsz: int
    batch: int
    device: str
    patience: int
    lr0: float
    weight_decay: float
    warmup_epochs: int
    box: float
    cls: float
    dfl: float
    degrees: float
    translate: float
    scale: float
    shear: float
    flipud: float
    fliplr: float
    mosaic: float
    mixup: float



@dataclass(frozen=True)
class ModelEvaluationConfig:
    root_dir: Path
    test_images_dir: Path
    test_labels_dir: Path
    model_path: Path
    data_yaml_path: Path
    metric_file_name: Path
    confidence_threshold: float
    iou_threshold: float



@dataclass(frozen=True)
class ModelEvaluationConfig:
    root_dir: Path
    test_images_dir: Path
    test_labels_dir: Path
    model_path: Path
    data_yaml_path: Path
    metric_file_name: Path
    confidence_threshold: float
    iou_threshold: float