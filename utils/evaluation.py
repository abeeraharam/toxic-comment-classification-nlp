# utils/evaluation.py

from sklearn import metrics

def roc_auc(predictions, target):
    """
    This method returns the AUC score when given the predictions and labels.
    
    Args:
        predictions (numpy.ndarray): The model's predictions.
        target (numpy.ndarray): The true labels.
        
    Returns:
        float: The ROC AUC score.
    """
    fpr, tpr, thresholds = metrics.roc_curve(target, predictions)
    roc_auc_score = metrics.auc(fpr, tpr)
    return roc_auc_score