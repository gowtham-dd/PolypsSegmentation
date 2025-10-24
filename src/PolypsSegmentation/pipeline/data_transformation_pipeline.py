# src/PolypsSegmentation/pipeline/stage_02_data_transformation.py

from PolypsSegmentation.config.configuration import ConfigurationManager
from PolypsSegmentation.components.DataTransformation import DataTransformation
from PolypsSegmentation import logger

STAGE_NAME = "Data Transformation stage"

class DataTransformationTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager()
        data_transformation_config = config.get_data_transformation_config()
        data_transformation = DataTransformation(config=data_transformation_config)
        
        # This will automatically skip if already completed
        transformation_result = data_transformation.transform()
        
        return transformation_result

if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STAGE_NAME} started <<<<<<")
        obj = DataTransformationTrainingPipeline()
        result = obj.main()
        
        if result and result.get('status') == 'completed':
            logger.info(f">>>>>> Stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
        else:
            logger.info(f">>>>>> Stage {STAGE_NAME} skipped (already completed) <<<<<<\n\nx==========x")
    
    except Exception as e:
        logger.exception(e)
        raise e