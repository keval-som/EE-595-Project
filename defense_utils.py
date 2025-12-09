"""
Defense Utilities for Data Poisoning Attacks
=============================================
Implements outlier detection using Isolation Forest with a trusted baseline model.

This module provides:
- Feature extraction using a trusted baseline model
- Outlier detection using Isolation Forest (per-class)
- Defense evaluation metrics (precision, recall, F1)
- Dataset cleansing utilities
- Comprehensive visualization tools for presentations

Author: AAI Project Team
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONSTANTS
# ============================================================
NUM_CLASSES = 43
SEED = 42

# GTSRB Class Names for visualization
GTSRB_CLASSES = {
    0: "20 km/h", 1: "30 km/h", 2: "50 km/h", 3: "60 km/h", 4: "70 km/h",
    5: "80 km/h", 6: "End 80", 7: "100 km/h", 8: "120 km/h", 9: "No passing",
    10: "No passing >3.5t", 11: "Priority", 12: "Priority road", 13: "Yield",
    14: "Stop", 15: "No vehicles", 16: "No >3.5t", 17: "No entry",
    18: "Caution", 19: "Left curve", 20: "Right curve", 21: "Double curve",
    22: "Bumpy road", 23: "Slippery", 24: "Narrows right", 25: "Road work",
    26: "Traffic signals", 27: "Pedestrians", 28: "Children", 29: "Bicycles",
    30: "Ice/snow", 31: "Wild animals", 32: "End limits", 33: "Right only",
    34: "Left only", 35: "Straight only", 36: "Right/straight", 37: "Left/straight",
    38: "Keep right", 39: "Keep left", 40: "Roundabout", 41: "End no passing",
    42: "End no pass >3.5t"
}


# ============================================================
# FEATURE EXTRACTION
# ============================================================
def extract_features(dataloader, model, device, use_penultimate=True):
    """
    Extracts features from all samples using a trusted baseline model.
    
    The key insight: Features from a TRUSTED model represent true visual content.
    Poisoned samples will have features that don't match their (corrupted) labels.
    
    Args:
        dataloader: DataLoader with (potentially poisoned) dataset
        model: Trusted baseline model (must have extract_penultimate_features method)
        device: Computation device (cuda/cpu)
        use_penultimate: If True, use 84-dim penultimate features; else 400-dim conv features
    
    Returns:
        features: numpy array (n_samples, feature_dim)
        labels: numpy array (n_samples,)
        indices: list of original dataset indices
    """
    model.eval()
    all_features = []
    all_labels = []
    all_indices = []
    
    current_idx = 0
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            images = images.to(device)
            
            if use_penultimate:
                # Use penultimate layer (84-dim) - more semantic features
                if hasattr(model, 'extract_penultimate_features'):
                    features = model.extract_penultimate_features(images)
                else:
                    # Fallback: manually extract from classifier layers
                    conv_features = model.feature_extractor(images)
                    conv_features = conv_features.view(conv_features.size(0), -1)
                    x = model.classifier[0](conv_features)  # Linear 400->120
                    x = model.classifier[1](x)              # ReLU
                    x = model.classifier[2](x)              # Linear 120->84
                    features = model.classifier[3](x)       # ReLU
            else:
                # Use conv features (400-dim) - lower-level features
                if hasattr(model, 'extract_features'):
                    features = model.extract_features(images)
                else:
                    features = model.feature_extractor(images)
                    features = features.view(features.size(0), -1)
            
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())
            
            batch_size = images.size(0)
            all_indices.extend(range(current_idx, current_idx + batch_size))
            current_idx += batch_size
    
    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    
    return features, labels, all_indices


# ============================================================
# OUTLIER DETECTION
# ============================================================
def detect_outliers_isolation_forest(features, labels, contamination='auto', verbose=True):
    """
    Detects outliers using Isolation Forest applied per-class.
    
    Per-class detection is crucial: poisoned samples will be outliers
    within their (wrong) class cluster because their features don't match.
    
    Args:
        features: numpy array (n_samples, feature_dim)
        labels: numpy array (n_samples,) - potentially poisoned labels
        contamination: Expected proportion of outliers ('auto' or float)
        verbose: Print progress information
    
    Returns:
        outlier_mask: boolean array (True = detected as outlier)
        outlier_indices: list of indices flagged as outliers
        outlier_scores: array of anomaly scores (lower = more anomalous)
    """
    n_samples = len(labels)
    outlier_scores = np.zeros(n_samples)
    predictions = np.ones(n_samples)  # 1 = inlier, -1 = outlier
    
    unique_classes = np.unique(labels)
    if verbose:
        print(f"  Running Isolation Forest on {len(unique_classes)} classes...")
    
    for class_id in unique_classes:
        class_mask = (labels == class_id)
        class_features = features[class_mask]
        class_indices = np.where(class_mask)[0]
        
        if len(class_features) < 10:  # Skip very small classes
            continue
        
        iso_forest = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=SEED,
            n_jobs=-1
        )
        
        class_predictions = iso_forest.fit_predict(class_features)
        class_scores = iso_forest.score_samples(class_features)
        
        predictions[class_indices] = class_predictions
        outlier_scores[class_indices] = class_scores
    
    outlier_mask = (predictions == -1)
    outlier_indices = np.where(outlier_mask)[0].tolist()
    
    if verbose:
        print(f"  Detected {len(outlier_indices)} outliers ({len(outlier_indices)/n_samples:.2%})")
    
    return outlier_mask, outlier_indices, outlier_scores


# ============================================================
# DEFENSE EVALUATION
# ============================================================
def evaluate_defense(detected_indices, true_poisoned_indices):
    """
    Evaluates the effectiveness of outlier detection defense.
    
    Args:
        detected_indices: Set/list of indices flagged by defense
        true_poisoned_indices: Set/list of actually poisoned indices
    
    Returns:
        metrics: Dictionary with comprehensive evaluation metrics
    """
    detected_set = set(detected_indices)
    poisoned_set = set(true_poisoned_indices)
    
    # Core metrics
    true_positives = len(detected_set & poisoned_set)
    false_positives = len(detected_set - poisoned_set)
    false_negatives = len(poisoned_set - detected_set)
    true_negatives = len(detected_set.symmetric_difference(poisoned_set)) - false_positives - false_negatives
    
    # Calculate rates
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    # Additional metrics
    total_poisoned = len(poisoned_set)
    total_detected = len(detected_set)
    
    metrics = {
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'defense_success_rate': recall,  # How many poisoned samples caught
        'total_poisoned': total_poisoned,
        'total_detected': total_detected,
        'poisoned_caught_pct': (true_positives / total_poisoned * 100) if total_poisoned > 0 else 0,
        'clean_flagged_pct': (false_positives / (len(detected_indices) + 1) * 100)
    }
    
    return metrics


def create_cleansed_dataset(base_dataset, outlier_indices):
    """
    Creates a cleansed dataset by removing detected outliers.
    
    Args:
        base_dataset: Original (poisoned) dataset
        outlier_indices: Indices to remove
    
    Returns:
        cleansed_dataset: Subset with outliers removed
    """
    all_indices = set(range(len(base_dataset)))
    clean_indices = list(all_indices - set(outlier_indices))
    clean_indices.sort()
    
    cleansed_dataset = Subset(base_dataset, clean_indices)
    
    return cleansed_dataset


# ============================================================
# MODEL LOADING
# ============================================================
def load_baseline_model(model_path, device, model_class=None, num_classes=NUM_CLASSES):
    """
    Loads a trusted baseline model for feature extraction.
    
    Args:
        model_path: Path to baseline_model.pth
        device: Computation device
        model_class: Model class (if None, uses LeNetGTSRB from data_poison_utils)
        num_classes: Number of output classes
    
    Returns:
        model: Loaded baseline model in eval mode
    """
    if model_class is None:
        from data_poison_utils import LeNetGTSRB
        model_class = LeNetGTSRB
    
    model = model_class(num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    print(f"✓ Baseline model loaded from: {model_path}")
    return model


# ============================================================
# COMPLETE DEFENSE PIPELINE
# ============================================================
def run_defense_pipeline(poisoned_loader, poisoned_dataset, baseline_model, device,
                         true_poisoned_indices=None, contamination='auto', verbose=True):
    """
    Runs the complete defense pipeline: feature extraction -> outlier detection -> evaluation.
    
    Args:
        poisoned_loader: DataLoader for poisoned dataset
        poisoned_dataset: The poisoned dataset object
        baseline_model: Trusted baseline model
        device: Computation device
        true_poisoned_indices: Optional set of actually poisoned indices (for evaluation)
        contamination: Isolation Forest contamination parameter
        verbose: Print progress information
    
    Returns:
        results: Dictionary with all detection results and metrics
    """
    if verbose:
        print("\n" + "="*60)
        print("DEFENSE PIPELINE: Outlier Detection")
        print("="*60)
    
    # Step 1: Extract features
    if verbose:
        print("\n[Step 1] Extracting features with TRUSTED baseline model...")
    features, labels, indices = extract_features(
        poisoned_loader, baseline_model, device, use_penultimate=True
    )
    if verbose:
        print(f"  Feature shape: {features.shape}")
    
    # Step 2: Detect outliers
    if verbose:
        print("\n[Step 2] Detecting outliers with Isolation Forest...")
    outlier_mask, detected_indices, outlier_scores = detect_outliers_isolation_forest(
        features, labels, contamination=contamination, verbose=verbose
    )
    
    # Get true poisoned indices if available
    if true_poisoned_indices is None:
        if hasattr(poisoned_dataset, 'get_poisoned_indices'):
            true_poisoned_indices = poisoned_dataset.get_poisoned_indices()
        elif hasattr(poisoned_dataset, 'flipped_indices'):
            true_poisoned_indices = poisoned_dataset.flipped_indices
        elif hasattr(poisoned_dataset, 'poisoned_indices'):
            true_poisoned_indices = poisoned_dataset.poisoned_indices
        else:
            true_poisoned_indices = set()
            if verbose:
                print("  ⚠ Warning: Could not determine true poisoned indices")
    
    # Step 3: Evaluate defense
    defense_metrics = None
    if true_poisoned_indices and len(true_poisoned_indices) > 0:
        if verbose:
            print("\n[Step 3] Evaluating defense effectiveness...")
        defense_metrics = evaluate_defense(detected_indices, true_poisoned_indices)
        if verbose:
            print(f"  True Positives (caught):  {defense_metrics['true_positives']}")
            print(f"  False Positives (clean flagged): {defense_metrics['false_positives']}")
            print(f"  False Negatives (missed): {defense_metrics['false_negatives']}")
            print(f"  Precision: {defense_metrics['precision']:.2%}")
            print(f"  Recall (Defense Success Rate): {defense_metrics['recall']:.2%}")
            print(f"  F1 Score: {defense_metrics['f1_score']:.2%}")
    
    # Step 4: Create cleansed dataset
    if verbose:
        print("\n[Step 4] Creating cleansed dataset...")
    cleansed_dataset = create_cleansed_dataset(poisoned_dataset, detected_indices)
    if verbose:
        print(f"  Original dataset size: {len(poisoned_dataset)}")
        print(f"  Cleansed dataset size: {len(cleansed_dataset)}")
        print(f"  Samples removed: {len(detected_indices)}")
    
    results = {
        'features': features,
        'labels': labels,
        'outlier_mask': outlier_mask,
        'detected_indices': detected_indices,
        'outlier_scores': outlier_scores,
        'defense_metrics': defense_metrics,
        'cleansed_dataset': cleansed_dataset,
        'true_poisoned_indices': true_poisoned_indices
    }
    
    return results


# ============================================================
# VISUALIZATION FUNCTIONS
# ============================================================

def visualize_clean_vs_poisoned_samples(clean_dataset, poisoned_dataset, 
                                        poisoned_indices, mean, std, 
                                        num_samples=5, figsize=(15, 6)):
    """
    Visualizes clean samples vs their poisoned counterparts.
    Shows the effect of poisoning on individual samples.
    """
    fig, axes = plt.subplots(2, num_samples, figsize=figsize)
    
    # Convert poisoned_indices to list if it's a set
    poisoned_list = list(poisoned_indices)[:num_samples]
    
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    
    for i, idx in enumerate(poisoned_list):
        # Get clean sample
        clean_img, clean_label = clean_dataset[idx]
        clean_img_display = clean_img * std_t + mean_t
        clean_img_display = clean_img_display.numpy().transpose(1, 2, 0)
        clean_img_display = np.clip(clean_img_display, 0, 1)
        
        # Get poisoned sample
        poisoned_img, poisoned_label = poisoned_dataset[idx]
        poisoned_img_display = poisoned_img * std_t + mean_t
        poisoned_img_display = poisoned_img_display.numpy().transpose(1, 2, 0)
        poisoned_img_display = np.clip(poisoned_img_display, 0, 1)
        
        # Plot clean
        axes[0, i].imshow(clean_img_display)
        axes[0, i].set_title(f"Clean\nLabel: {clean_label}", fontsize=10)
        axes[0, i].axis('off')
        
        # Plot poisoned
        axes[1, i].imshow(poisoned_img_display)
        axes[1, i].set_title(f"Poisoned\nLabel: {poisoned_label}", fontsize=10, color='red')
        axes[1, i].axis('off')
    
    axes[0, 0].set_ylabel("Clean", fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel("Poisoned", fontsize=12, fontweight='bold')
    
    plt.suptitle("Clean vs Poisoned Samples Comparison", fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def visualize_feature_space_pca(features, labels, outlier_mask, true_poisoned_mask,
                                figsize=(14, 6)):
    """
    Visualizes feature space using PCA, showing detected outliers vs true poisoned samples.
    """
    # Reduce to 2D with PCA
    pca = PCA(n_components=2)
    features_2d = pca.fit_transform(features)
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Plot 1: True distribution (clean vs poisoned)
    ax1 = axes[0]
    clean_mask = ~true_poisoned_mask
    ax1.scatter(features_2d[clean_mask, 0], features_2d[clean_mask, 1],
                c='#3498db', alpha=0.3, s=15, label='Clean samples')
    ax1.scatter(features_2d[true_poisoned_mask, 0], features_2d[true_poisoned_mask, 1],
                c='#e74c3c', alpha=0.7, s=30, label='Poisoned samples')
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)')
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)')
    ax1.set_title('Ground Truth: Clean vs Poisoned', fontweight='bold')
    ax1.legend()
    
    # Plot 2: Detection results (inliers vs detected outliers)
    ax2 = axes[1]
    inlier_mask = ~outlier_mask
    ax2.scatter(features_2d[inlier_mask, 0], features_2d[inlier_mask, 1],
                c='#2ecc71', alpha=0.3, s=15, label='Inliers (kept)')
    ax2.scatter(features_2d[outlier_mask, 0], features_2d[outlier_mask, 1],
                c='#9b59b6', alpha=0.7, s=30, label='Outliers (removed)')
    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)')
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)')
    ax2.set_title('Detection Results: Inliers vs Outliers', fontweight='bold')
    ax2.legend()
    
    plt.suptitle('Feature Space Analysis (PCA Projection)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def visualize_outlier_score_distribution(outlier_scores, true_poisoned_mask, figsize=(12, 5)):
    """
    Visualizes the distribution of outlier scores for clean vs poisoned samples.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    clean_scores = outlier_scores[~true_poisoned_mask]
    poisoned_scores = outlier_scores[true_poisoned_mask]
    
    # Histogram
    ax1 = axes[0]
    ax1.hist(clean_scores, bins=50, alpha=0.7, label='Clean samples', color='#3498db', density=True)
    ax1.hist(poisoned_scores, bins=50, alpha=0.7, label='Poisoned samples', color='#e74c3c', density=True)
    ax1.set_xlabel('Isolation Forest Score (lower = more anomalous)')
    ax1.set_ylabel('Density')
    ax1.set_title('Score Distribution', fontweight='bold')
    ax1.legend()
    
    # Box plot
    ax2 = axes[1]
    data = [clean_scores, poisoned_scores]
    bp = ax2.boxplot(data, labels=['Clean', 'Poisoned'], patch_artist=True)
    bp['boxes'][0].set_facecolor('#3498db')
    bp['boxes'][1].set_facecolor('#e74c3c')
    ax2.set_ylabel('Isolation Forest Score')
    ax2.set_title('Score Comparison', fontweight='bold')
    
    plt.suptitle('Outlier Score Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def visualize_detection_confusion_matrix(detected_indices, true_poisoned_indices, 
                                          total_samples, figsize=(8, 6)):
    """
    Visualizes confusion matrix for outlier detection.
    """
    detected_set = set(detected_indices)
    poisoned_set = set(true_poisoned_indices)
    
    # Calculate confusion matrix values
    tp = len(detected_set & poisoned_set)
    fp = len(detected_set - poisoned_set)
    fn = len(poisoned_set - detected_set)
    tn = total_samples - tp - fp - fn
    
    cm = np.array([[tn, fp], [fn, tp]])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Predicted Clean', 'Predicted Poisoned'],
                yticklabels=['Actually Clean', 'Actually Poisoned'],
                annot_kws={'size': 14})
    
    ax.set_title('Detection Confusion Matrix', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    
    # Add percentages
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.7, f'({cm[i,j]/total:.1%})', 
                   ha='center', va='center', fontsize=10, color='gray')
    
    plt.tight_layout()
    return fig


def visualize_defense_metrics(defense_metrics, figsize=(10, 6)):
    """
    Visualizes defense metrics as a bar chart.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    metrics = ['Precision', 'Recall\n(Defense Rate)', 'F1 Score']
    values = [
        defense_metrics['precision'] * 100,
        defense_metrics['recall'] * 100,
        defense_metrics['f1_score'] * 100
    ]
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    
    bars = ax.bar(metrics, values, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.annotate(f'{val:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_ylim(0, 110)
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Defense Performance Metrics', fontsize=14, fontweight='bold')
    ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig


def visualize_accuracy_comparison(baseline_acc, compromised_acc, restored_acc, 
                                   attack_name="Attack", figsize=(10, 6)):
    """
    Visualizes accuracy comparison: Baseline vs Compromised vs Restored.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    categories = ['Baseline\n(Clean)', 'Compromised\n(Poisoned)', 'Restored\n(After Defense)']
    values = [baseline_acc, compromised_acc, restored_acc]
    colors = ['#2ecc71', '#e74c3c', '#3498db']
    
    bars = ax.bar(categories, values, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.annotate(f'{val:.2f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Add recovery arrow
    if restored_acc > compromised_acc:
        recovery = restored_acc - compromised_acc
        ax.annotate('', xy=(2, restored_acc - 1), xytext=(1, compromised_acc + 1),
                    arrowprops=dict(arrowstyle='->', color='green', lw=2))
        ax.text(1.5, (compromised_acc + restored_acc) / 2, f'+{recovery:.1f}%',
                ha='center', va='center', fontsize=10, color='green', fontweight='bold')
    
    ax.set_ylim(0, 105)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title(f'Model Accuracy: {attack_name}', fontsize=14, fontweight='bold')
    ax.axhline(y=baseline_acc, color='#2ecc71', linestyle='--', alpha=0.5, label='Baseline')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig


def visualize_multi_attack_comparison(results_dict, baseline_acc, figsize=(14, 6)):
    """
    Visualizes comparison across multiple attack types/rates.
    
    Args:
        results_dict: Dictionary with attack_name -> {'compromised_acc', 'restored_acc', 'defense_metrics'}
        baseline_acc: Baseline model accuracy
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    attack_names = list(results_dict.keys())
    n_attacks = len(attack_names)
    
    # Plot 1: Accuracy Comparison
    ax1 = axes[0]
    x = np.arange(n_attacks)
    width = 0.25
    
    baseline_vals = [baseline_acc] * n_attacks
    compromised_vals = [results_dict[k].get('compromised_acc', 0) for k in attack_names]
    restored_vals = [results_dict[k].get('restored_acc', 0) for k in attack_names]
    
    bars1 = ax1.bar(x - width, baseline_vals, width, label='Baseline', color='#2ecc71', alpha=0.9)
    bars2 = ax1.bar(x, compromised_vals, width, label='Compromised', color='#e74c3c', alpha=0.9)
    bars3 = ax1.bar(x + width, restored_vals, width, label='Restored', color='#3498db', alpha=0.9)
    
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Accuracy: Baseline vs Compromised vs Restored', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(k) for k in attack_names], fontsize=10)
    ax1.legend(loc='lower right')
    ax1.set_ylim(0, 105)
    ax1.axhline(y=baseline_acc, color='#2ecc71', linestyle='--', alpha=0.5)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax1.annotate(f'{height:.1f}%',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 2),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=8)
    
    # Plot 2: Defense Metrics
    ax2 = axes[1]
    
    recalls = []
    precisions = []
    f1_scores = []
    
    for k in attack_names:
        metrics = results_dict[k].get('defense_metrics', {})
        recalls.append(metrics.get('recall', 0) * 100)
        precisions.append(metrics.get('precision', 0) * 100)
        f1_scores.append(metrics.get('f1_score', 0) * 100)
    
    bars1 = ax2.bar(x - width, recalls, width, label='Recall (Defense Rate)', color='#9b59b6', alpha=0.9)
    bars2 = ax2.bar(x, precisions, width, label='Precision', color='#f39c12', alpha=0.9)
    bars3 = ax2.bar(x + width, f1_scores, width, label='F1 Score', color='#1abc9c', alpha=0.9)
    
    ax2.set_ylabel('Score (%)', fontsize=12)
    ax2.set_title('Defense Effectiveness Metrics', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(k) for k in attack_names], fontsize=10)
    ax2.legend(loc='lower right')
    ax2.set_ylim(0, 105)
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax2.annotate(f'{height:.1f}%',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 2),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=8)
    
    plt.suptitle('Defense Results Across Attack Configurations', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def create_summary_table(results_dict, baseline_acc):
    """
    Creates a summary table for presentation.
    
    Returns:
        summary_df: A formatted summary string
    """
    print("\n" + "="*90)
    print("DEFENSE RESULTS SUMMARY")
    print("="*90)
    print(f"{'Attack':<20} {'Compromised':<15} {'Restored':<15} {'Recovery':<12} {'Precision':<12} {'Recall':<12} {'F1':<10}")
    print("-"*90)
    
    for attack_name, data in results_dict.items():
        comp_acc = data.get('compromised_acc', 0)
        rest_acc = data.get('restored_acc', 0)
        recovery = rest_acc - comp_acc
        metrics = data.get('defense_metrics', {})
        
        print(f"{str(attack_name):<20} "
              f"{comp_acc:>12.2f}% "
              f"{rest_acc:>12.2f}% "
              f"{'+' if recovery >= 0 else ''}{recovery:>9.2f}% "
              f"{metrics.get('precision', 0)*100:>10.1f}% "
              f"{metrics.get('recall', 0)*100:>10.1f}% "
              f"{metrics.get('f1_score', 0)*100:>8.1f}%")
    
    print("-"*90)
    print(f"{'Baseline (Reference)':<20} {baseline_acc:>12.2f}%")
    print("="*90)


def plot_training_comparison(baseline_history, compromised_history, restored_history,
                              attack_name="Attack", figsize=(14, 5)):
    """
    Plots training curves comparison between baseline, compromised, and restored models.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    epochs = range(1, len(baseline_history['val_acc']) + 1)
    
    # Accuracy plot
    ax1 = axes[0]
    ax1.plot(epochs, baseline_history['val_acc'], 'g-', linewidth=2, label='Baseline', marker='o', markersize=4)
    ax1.plot(epochs, compromised_history['val_acc'], 'r-', linewidth=2, label='Compromised', marker='s', markersize=4)
    ax1.plot(epochs, restored_history['val_acc'], 'b-', linewidth=2, label='Restored', marker='^', markersize=4)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Validation Accuracy (%)')
    ax1.set_title('Validation Accuracy Over Training', fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Loss plot
    ax2 = axes[1]
    ax2.plot(epochs, baseline_history['val_loss'], 'g-', linewidth=2, label='Baseline', marker='o', markersize=4)
    ax2.plot(epochs, compromised_history['val_loss'], 'r-', linewidth=2, label='Compromised', marker='s', markersize=4)
    ax2.plot(epochs, restored_history['val_loss'], 'b-', linewidth=2, label='Restored', marker='^', markersize=4)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation Loss')
    ax2.set_title('Validation Loss Over Training', fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.suptitle(f'Training Curves Comparison: {attack_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def get_model_predictions(model, dataloader, device):
    """
    Gets model predictions for confusion matrix and classification report.
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    return np.array(all_preds), np.array(all_labels)


def plot_confusion_matrices(baseline_preds, baseline_labels,
                            compromised_preds, compromised_labels,
                            restored_preds, restored_labels,
                            num_classes=NUM_CLASSES, figsize=(18, 5)):
    """
    Plots confusion matrices for baseline, compromised, and restored models.
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    cms = [
        confusion_matrix(baseline_labels, baseline_preds),
        confusion_matrix(compromised_labels, compromised_preds),
        confusion_matrix(restored_labels, restored_preds)
    ]
    titles = ['Baseline Model', 'Compromised Model', 'Restored Model']
    
    for ax, cm, title in zip(axes, cms, titles):
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_normalized = np.nan_to_num(cm_normalized)
        
        sns.heatmap(cm_normalized, ax=ax, cmap='Blues', cbar=True,
                    square=True, xticklabels=False, yticklabels=False)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        
        # Add accuracy annotation
        acc = np.trace(cm) / cm.sum() * 100
        ax.text(0.5, -0.1, f'Accuracy: {acc:.2f}%', 
                transform=ax.transAxes, ha='center', fontsize=10, fontweight='bold')
    
    plt.suptitle('Model Prediction Confusion Matrices (Normalized)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

