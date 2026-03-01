import os
import yaml
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from data_loader import create_data_loaders

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def plot_curves(history, model_name="Model"):
    """
    Plots training & validation accuracy and loss curves.
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title(f'{model_name} Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title(f'{model_name} Training and Validation Loss')
    
    plt.savefig(f"reports/plots/{model_name.lower().replace(' ', '_')}_curves.png")
    plt.show()

def evaluate_model(model_path, test_ds, classes, model_name="Model"):
    """
    Evaluates a saved model on the test dataset and generates metrics + confusion matrix.
    """
    config = load_config()
    if not os.path.exists(model_path):
        print(f"Model {model_path} not found. Train first.")
        return None
        
    model = tf.keras.models.load_model(model_path)
    
    print(f"\\n--- Evaluating {model_name} ---")
    y_true = []
    y_pred = []
    
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels, axis=1))
        y_pred.extend(np.argmax(preds, axis=1))
        
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted')
    rec = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel('Predicted')
    plt.ylabel('True')
    
    os.makedirs('reports/confusion_matrices', exist_ok=True)
    plt.savefig(f"reports/confusion_matrices/{model_name.lower().replace(' ', '_')}_cm.png")
    plt.close()
    
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}

def compare_models(metrics_dict):
    """
    Creates a markdown table comparing all models.
    """
    print("\\n--- Model Comparison ---")
    print("| Metric | Custom CNN | MobileNetV2 |")
    print("|--------|------------|-------------|")
    
    for metric in ['accuracy', 'precision', 'recall', 'f1']:
        cnn_val = metrics_dict.get('CNN', {}).get(metric, 0)
        mob_val = metrics_dict.get('MobileNetV2', {}).get(metric, 0)
        print(f"| {metric.capitalize()} | {cnn_val:.4f} | {mob_val:.4f} |")

if __name__ == "__main__":
    config = load_config()
    _, _, test_ds = create_data_loaders()
    classes = config['data']['classes']
    
    metrics = {}
    
    cnn_metrics = evaluate_model(config['model']['custom_cnn_path'], test_ds, classes, "CNN")
    if cnn_metrics: metrics['CNN'] = cnn_metrics
        
    mob_metrics = evaluate_model(config['model']['mobilenet_path'], test_ds, classes, "MobileNetV2")
    if mob_metrics: metrics['MobileNetV2'] = mob_metrics
        
    if metrics:
        compare_models(metrics)
