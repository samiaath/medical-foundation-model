from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score
import torch
import numpy as np

def calculate_multi_label_metrics(y_true, y_pred, threshold=0.5):
    """
    Computes metrics for Multi-Label tasks (ChestXray).
    """
    # Convert logits to probs if not already
    if np.min(y_pred) < 0 or np.max(y_pred) > 1:
        y_pred = 1 / (1 + np.exp(-y_pred)) # Sigmoid
        
    y_pred_binary = (y_pred > threshold).astype(int)
    
    results = {}
    
    # AUC per class then macro average
    try:
        results['auc'] = roc_auc_score(y_true, y_pred, average='macro')
    except ValueError:
        results['auc'] = 0.5 # Fail safe for batches with only one class present
        
    results['f1'] = f1_score(y_true, y_pred_binary, average='macro')
    results['accuracy'] = accuracy_score(y_true, y_pred_binary) # Exact match ratio
    
    return results

def calculate_multi_class_metrics(y_true, y_pred):
    """
    Computes metrics for Multi-Class tasks (HAM10000, BraTS Classification).
    """
    # Softmax
    if np.min(y_pred) < 0 or np.max(y_pred) > 1:
        exp_x = np.exp(y_pred - np.max(y_pred, axis=1, keepdims=True))
        y_prob = exp_x / np.sum(exp_x, axis=1, keepdims=True)
    else:
        y_prob = y_pred
        
    y_pred_labels = np.argmax(y_prob, axis=1)
    
    results = {}
    results['accuracy'] = accuracy_score(y_true, y_pred_labels)
    results['f1'] = f1_score(y_true, y_pred_labels, average='macro')
    
    # AUC needs OVR for multi-class
    try:
        results['auc'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
    except ValueError:
        results['auc'] = 0.5
        
    return results

def calculate_metrics(y_true, y_pred, task_name='ChestXray'):
    if task_name == 'ChestXray':
        return calculate_multi_label_metrics(y_true, y_pred)
    else:
        # Both BraTS (if classification) and HAM10000 are Multi-Class
        return calculate_multi_class_metrics(y_true, y_pred)
