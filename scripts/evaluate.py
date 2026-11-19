import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import argparse
import yaml

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

from src.data.dataset import NeutrinoDataSet
from src.data.dataloader import get_dataloaders
from src.models.model import NeutrinoTransformer

# import this script in a jupyter notebook to make visualization plots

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

def get_predictions(config,dataloader, model, device):
    model.eval() # Set the model to evaluation mode
    all_pred_p4 = []
    all_pred_flavor = []

    with torch.no_grad(): # Disable gradient calculation
        for batch_idx, batch in enumerate(dataloader):
            # Move batch data to the correct device
            particles = torch.stack([batch[col].to(device) for col in config['branches_vector_selected']], dim=-1)
            scalars = torch.stack([batch[col].to(device) for col in config['branches_scalar_selected']], dim=-1)
            padding_mask = batch["attention_mask"].to(device)

            # Forward pass
            pred_p4, pred_flavor = model(particles, scalars, padding_mask)

            all_pred_p4.append(pred_p4.cpu())
            all_pred_flavor.append(pred_flavor.cpu())

    # Concatenate all predictions into single tensors
    return torch.cat(all_pred_p4), torch.cat(all_pred_flavor)    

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

def plot_residuals(true_vals, pred_vals, target_names=None, title='Residuals', xlabel='Residual (Pred - True)', color='blue'):
    import matplotlib.pyplot as plt
    import torch
    import numpy as np
    
    if isinstance(pred_vals, torch.Tensor):
        pred_vals = pred_vals.detach().cpu().numpy()
    if isinstance(true_vals, torch.Tensor):
        true_vals = true_vals.detach().cpu().numpy()
        
    residuals = pred_vals - true_vals
    
    if len(residuals.shape) > 1 and residuals.shape[1] > 1:
        # Multi-dimensional targets: plot subplots for each
        num_features = residuals.shape[1]
        cols = 2
        rows = (num_features + 1) // 2
        fig, axs = plt.subplots(rows, cols, figsize=(12, 4 * rows))
        axs = axs.flatten()
        colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown', 'pink', 'gray']
        
        for i in range(num_features):
            name = target_names[i] if (target_names and i < len(target_names)) else f'Feature {i}'
            c = colors[i % len(colors)]
            axs[i].hist(residuals[:, i], bins=100, density=True, alpha=0.7, color=c, edgecolor='black')
            axs[i].set_title(f'Residuals for {name}')
            axs[i].set_xlabel(xlabel)
            axs[i].set_ylabel('Density')
            axs[i].grid(True, linestyle='--', alpha=0.5)
            
        # Hide extra subplots if any
        for j in range(num_features, len(axs)):
            axs[j].axis('off')
            
        plt.tight_layout()
        plt.show()
    else:
        fig = plt.figure(figsize=(10, 6))
        plt.hist(residuals, bins=100, density=True, alpha=0.7, color=color, edgecolor='black')
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel('Density')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.show()
