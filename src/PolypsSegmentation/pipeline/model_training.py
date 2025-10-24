# src/PolypsSegmentation/pipeline/stage_03_model_trainer.py

from PolypsSegmentation.config.configuration import ConfigurationManager
from PolypsSegmentation.components.ModelTraining import ModelTrainer
from PolypsSegmentation import logger

STAGE_NAME = "Model Trainer stage"

class ModelTrainerTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager()
        
        # Get model trainer config
        model_trainer_config = config.get_model_trainer_config()
        
        # Initialize and train model
        model_trainer = ModelTrainer(config=model_trainer_config)
        
        # Train model (will skip if already exists)
        training_result = model_trainer.train()
        
        return training_result

if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STAGE_NAME} started <<<<<<")
        obj = ModelTrainerTrainingPipeline()
        result = obj.main()
        
        if result['status'] == 'completed':
            logger.info(f" Model trained successfully!")
            logger.info(f" Model: {result['model_name']}")
            logger.info(f" Epochs: {result['epochs']}")
            logger.info(f" Model saved at: {result['model_path']}")
            logger.info(f">>>>>> Stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
        else:
            logger.info(f">>>>>> Stage {STAGE_NAME} skipped (model already exists) <<<<<<\n\nx==========x")
    
    except Exception as e:
        logger.exception(e)
        raise e