# src/PolypsSegmentation/pipeline/stage_04_model_evaluation.py

from PolypsSegmentation.config.configuration import ConfigurationManager
from PolypsSegmentation.components.ModelEvaluation import ModelEvaluation
from PolypsSegmentation import logger

STAGE_NAME = "Model Evaluation stage"

class ModelEvaluationTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager()
        model_evaluation_config = config.get_model_evaluation_config()
        model_evaluation = ModelEvaluation(config=model_evaluation_config)
        
        # Evaluate model (will skip if metrics already exist)
        evaluation_result = model_evaluation.evaluate()
        
        return evaluation_result

if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STAGE_NAME} started <<<<<<")
        obj = ModelEvaluationTrainingPipeline()
        result = obj.main()
        
        if result['status'] == 'completed':
            logger.info(f" Evaluation completed successfully!")
            logger.info(f" Precision: {result['precision']*100:.2f}%")
            logger.info(f" Recall: {result['recall']*100:.2f}%")
            logger.info(f" F1-Score: {result['f1_score']*100:.2f}%")
            logger.info(f" Mean IoU: {result['mean_iou']*100:.2f}%")
            logger.info(f" Test images: {result['test_images']}")
            logger.info(f" Metrics saved at: {result['metrics_file']}")
            logger.info(f">>>>>> Stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
        else:
            logger.info(f">>>>>> Stage {STAGE_NAME} skipped (evaluation already completed) <<<<<<\n\nx==========x")
    
    except Exception as e:
        logger.exception(e)
        raise e