import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def save_model_weights(model, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(model.state_dict(), filepath)
    print(f"Model weights saved to {filepath}")

def load_model_weights(model, filepath, device='cpu'):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No saved weights found at {filepath}")
    model.load_state_dict(torch.load(filepath, map_location=torch.device(device)))
    print(f"Model weights loaded from {filepath}")
    return model

def evaluate_classifier(true_labels, predicted_logits, class_names=None):
    if class_names is None:
        class_names = ['Electron Neutrino', 'Muon Neutrino', 'Tau Neutrino']
    
    predicted_labels = torch.argmax(predicted_logits, dim=1).numpy()
    cm = confusion_matrix(true_labels, predicted_labels, labels=list(range(len(class_names))))
    
    fig = plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix for Neutrino Flavor Classification')
    plt.show()
    
    per_class_accuracy = cm.diagonal() / (cm.sum(axis=1) + 1e-9)
    print("Per-Class Accuracy:")
    for i, acc in enumerate(per_class_accuracy):
        print(f"  {class_names[i]}: {acc:.4f}")
        
    overall_accuracy = np.trace(cm) / np.sum(cm)
    print(f"\nOverall Accuracy: {overall_accuracy:.4f}")
    return cm

def evaluate_regressor(true_p4, pred_p4, target_names=None):
    if target_names is None:
        target_names = ['enu_truth', 'nu_dcosx_truth', 'nu_dcosy_truth', 'nu_dcosz_truth']
        
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    axs = axs.flatten()
    
    for i in range(len(target_names)):
        ax = axs[i]
        true_vals = true_p4[:, i]
        pred_vals = pred_p4[:, i]
        
        ax.scatter(true_vals, pred_vals, alpha=0.3, s=5)
        ax.set_title(f'True vs. Predicted {target_names[i]}')
        ax.set_xlabel('True Value')
        ax.set_ylabel('Predicted Value')
        
        min_val = min(true_vals.min(), pred_vals.min())
        max_val = max(true_vals.max(), pred_vals.max())
        ax.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', label='Perfect Prediction')
        ax.legend()
        ax.grid(True)
        
    plt.tight_layout()
    plt.show()

def plot_residuals(true_vals, pred_vals, title='Resolution', xlabel='Residual', xlim=None, color='skyblue'):
    residuals = pred_vals - true_vals
    fig = plt.figure(figsize=(10, 6))
    plt.hist(residuals, bins=100, density=True, alpha=0.7, color=color, edgecolor='black')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Probability Density')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    mean_res = np.mean(residuals)
    std_res = np.std(residuals)
    plt.axvline(mean_res, color='red', linestyle='dashed', linewidth=1, label=f'Mean: {mean_res:.3f}')
    plt.axvline(0, color='gray', linestyle='dotted', linewidth=1, label='Perfect Prediction (0)')
    plt.text(0.5, 0.8 * plt.gca().get_ylim()[1], f'Std: {std_res:.3f}', fontsize=12, fontweight='bold')
    plt.legend()
    
    if xlim:
        plt.xlim(xlim)


def main():
    '''
    load the onfig
    '''
    pass


if __name__=='__main__':
    main()