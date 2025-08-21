"""
Face Recognition Evaluation Metrics

This module provides comprehensive evaluation metrics for face recognition models
including retrieval metrics, similarity distributions, and child-adult confusion analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, roc_curve, auc,
    precision_score, recall_score, f1_score
)
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns


def compute_retrieval_metrics(
    query_embeddings: Dict[str, np.ndarray],
    gallery_embeddings: Dict[str, List[np.ndarray]],
    query_labels: List[str],
    gallery_labels: List[str],
    top_k_values: List[int] = [10, 25, 50, 100],
    similarity_metric: str = "cosine"
) -> Dict[str, float]:
    """
    Compute retrieval metrics for face recognition evaluation.
    
    Args:
        query_embeddings: Dictionary mapping query IDs to embedding vectors
        gallery_embeddings: Dictionary mapping gallery IDs to lists of embedding vectors
        query_labels: List of query labels (person IDs)
        gallery_labels: List of gallery labels (person IDs)
        top_k_values: List of K values for precision@K and recall@K
        similarity_metric: Similarity metric to use ("cosine" or "euclidean")
        
    Returns:
        Dictionary containing retrieval metrics
    """
    metrics = {}

    # Ensure consistent ordering using query_labels
    def _is_numeric_vector(x: Any) -> bool:
        try:
            arr = np.asarray(x, dtype=np.float32)
            return arr.ndim == 1 and arr.size > 0 and np.isfinite(arr).all()
        except Exception:
            return False

    # Build query matrix in the provided label order; filter invalid
    q_vec_list: List[np.ndarray] = []
    q_lbl_list: List[str] = []
    for qlbl in query_labels:
        if qlbl in query_embeddings and _is_numeric_vector(query_embeddings[qlbl]):
            q_vec_list.append(np.asarray(query_embeddings[qlbl], dtype=np.float32))
            q_lbl_list.append(qlbl)
    if not q_vec_list:
        return {k: 0.0 for k in [
            *(f'precision_at_{k}' for k in top_k_values),
            *(f'recall_at_{k}' for k in top_k_values),
            'mAP'
        ]}

    # Build gallery matrix in the same flattening order as gallery_labels
    g_vec_list: List[np.ndarray] = []
    for gid, embs in gallery_embeddings.items():
        for emb in embs:
            if _is_numeric_vector(emb):
                g_vec_list.append(np.asarray(emb, dtype=np.float32))

    # Stack into arrays
    query_vecs = np.stack(q_vec_list, axis=0)
    gallery_vecs = np.stack(g_vec_list, axis=0) if g_vec_list else np.zeros((0, query_vecs.shape[1]), dtype=np.float32)

    sim_metric = (similarity_metric or "cosine").lower()
    if sim_metric == "cosine" or gallery_vecs.shape[0] == 0:
        # Normalize vectors for cosine similarity
        query_vecs = query_vecs / (np.linalg.norm(query_vecs, axis=1, keepdims=True) + 1e-8)
        if gallery_vecs.shape[0] > 0:
            gallery_vecs = gallery_vecs / (np.linalg.norm(gallery_vecs, axis=1, keepdims=True) + 1e-8)
            similarity_matrix = np.dot(query_vecs, gallery_vecs.T)
        else:
            similarity_matrix = np.zeros((query_vecs.shape[0], 0), dtype=np.float32)
    else:  # euclidean
        # Convert to distance matrix, then to similarity
        distances = np.linalg.norm(query_vecs[:, np.newaxis, :] - gallery_vecs[np.newaxis, :, :], axis=2)
        similarity_matrix = 1.0 / (1.0 + distances)
    
    # Compute precision@K and recall@K for each query
    all_precisions = {k: [] for k in top_k_values}
    all_recalls = {k: [] for k in top_k_values}
    
    for i, query_id in enumerate(q_lbl_list):
        query_label = query_id
        similarities = similarity_matrix[i]
        
        # Get indices sorted by similarity (descending)
        sorted_indices = np.argsort(similarities)[::-1]
        
        # Compute precision and recall at each K
        for k in top_k_values:
            top_k_indices = sorted_indices[:k]
            top_k_labels = [gallery_labels[idx] for idx in top_k_indices]
            
            # Precision@K: fraction of top-K results that are correct
            correct_matches = sum(1 for label in top_k_labels if label == query_label)
            precision_at_k = correct_matches / k
            all_precisions[k].append(precision_at_k)
            
            # Recall@K: fraction of all correct matches found in top-K
            total_correct = sum(1 for label in gallery_labels if label == query_label)
            recall_at_k = correct_matches / total_correct if total_correct > 0 else 0
            all_recalls[k].append(recall_at_k)
    
    # Average metrics across queries
    for k in top_k_values:
        metrics[f'precision_at_{k}'] = np.mean(all_precisions[k])
        metrics[f'recall_at_{k}'] = np.mean(all_recalls[k])
    
    # Compute mAP (mean Average Precision)
    aps = []
    for i, query_id in enumerate(q_lbl_list):
        query_label = query_id
        similarities = similarity_matrix[i]
        
        # Create binary labels for this query
        binary_labels = np.array([1 if label == query_label else 0 for label in gallery_labels])
        
        # Compute average precision
        ap = average_precision_score(binary_labels, similarities)
        aps.append(ap)
    
    metrics['mAP'] = np.mean(aps)
    
    return metrics


def compute_similarity_distributions(
    same_person_scores: List[float],
    different_person_scores: List[float],
    fpr_targets: List[float] = [1e-3, 1e-4]
) -> Dict[str, Any]:
    """
    Compute similarity score distributions and optimal thresholds.
    
    Args:
        same_person_scores: Similarity scores for same person pairs
        different_person_scores: Similarity scores for different person pairs
        fpr_targets: Target false positive rates for threshold computation
        
    Returns:
        Dictionary containing distribution statistics and optimal thresholds
    """
    same_person_scores = np.array(same_person_scores, dtype=np.float32)
    different_person_scores = np.array(different_person_scores, dtype=np.float32)
    
    # Basic statistics
    stats_dict = {
        'same_person_mean': float(np.mean(same_person_scores)),
        'same_person_std': float(np.std(same_person_scores)),
        'same_person_min': float(np.min(same_person_scores)),
        'same_person_max': float(np.max(same_person_scores)),
        'different_person_mean': float(np.mean(different_person_scores)),
        'different_person_std': float(np.std(different_person_scores)),
        'different_person_min': float(np.min(different_person_scores)),
        'different_person_max': float(np.max(different_person_scores)),
    }
    
    # Compute optimal thresholds at target FPRs
    thresholds = {}
    # Guard for empty inputs
    if different_person_scores.size == 0 or same_person_scores.size == 0:
        for f in fpr_targets:
            try:
                fval = float(f)
            except Exception:
                fval = 0.0
            key = f"fpr_{format(fval, 'g')}"
            thresholds[key] = {
                'threshold': 0.0,
                'tpr': 0.0,
                'fpr': float(fval)
            }
    else:
        sorted_scores = np.sort(different_person_scores)
        n = len(sorted_scores)
        for f in fpr_targets:
            try:
                fval = float(f)
            except Exception:
                fval = 0.0
            # Compute index safely within bounds
            idx = int(np.floor((1.0 - fval) * n))
            idx = max(0, min(n - 1, idx))
            threshold = sorted_scores[idx]
            # Compute TPR at this threshold
            tpr = float(np.mean(same_person_scores >= threshold)) if same_person_scores.size > 0 else 0.0
            key = f"fpr_{format(fval, 'g')}"
            thresholds[key] = {
                'threshold': float(threshold),
                'tpr': float(tpr),
                'fpr': float(fval)
            }
    
    # Compute best F1 threshold
    all_scores = np.concatenate([same_person_scores, different_person_scores])
    all_labels = np.concatenate([np.ones_like(same_person_scores), np.zeros_like(different_person_scores)])
    
    best_f1 = 0
    best_threshold = 0
    best_precision = 0
    best_recall = 0
    
    for threshold in np.unique(all_scores):
        predictions = (all_scores >= threshold).astype(int)
        precision = precision_score(all_labels, predictions, zero_division=0)
        recall = recall_score(all_labels, predictions, zero_division=0)
        f1 = f1_score(all_labels, predictions, zero_division=0)
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
            best_precision = precision
            best_recall = recall
    
    thresholds['best_f1'] = {
        'threshold': float(best_threshold),
        'f1': float(best_f1),
        'precision': float(best_precision),
        'recall': float(best_recall)
    }
    
    # Compute EER (Equal Error Rate)
    fpr, tpr, thresholds_roc = roc_curve(all_labels, all_scores)
    fnr = 1 - tpr
    eer_threshold_idx = np.argmin(np.abs(fpr - fnr))
    eer_threshold = thresholds_roc[eer_threshold_idx]
    eer = fpr[eer_threshold_idx]
    
    thresholds['eer'] = {
        'threshold': float(eer_threshold),
        'eer': float(eer)
    }
    
    return {
        'statistics': stats_dict,
        'thresholds': thresholds,
        'distributions': {
            'same_person_scores': same_person_scores.tolist(),
            'different_person_scores': different_person_scores.tolist()
        }
    }


def evaluate_child_adult_confusion(
    child_embeddings: List[np.ndarray],
    adult_embeddings: List[np.ndarray],
    similarity_metric: str = "cosine"
) -> Dict[str, float]:
    """
    Evaluate child-adult confusion rates for face recognition models.
    
    Args:
        child_embeddings: List of embedding vectors for child faces
        adult_embeddings: List of embedding vectors for adult faces
        similarity_metric: Similarity metric to use
        
    Returns:
        Dictionary containing child-adult confusion metrics
    """
    child_embeddings = np.array(child_embeddings)
    adult_embeddings = np.array(adult_embeddings)
    
    # Compute similarities between child and adult embeddings
    if similarity_metric == "cosine":
        # Normalize vectors
        child_embeddings = child_embeddings / (np.linalg.norm(child_embeddings, axis=1, keepdims=True) + 1e-8)
        adult_embeddings = adult_embeddings / (np.linalg.norm(adult_embeddings, axis=1, keepdims=True) + 1e-8)
        similarities = np.dot(child_embeddings, adult_embeddings.T)
    else:  # euclidean
        distances = np.linalg.norm(child_embeddings[:, np.newaxis] - adult_embeddings, axis=2)
        similarities = 1 / (1 + distances)
    
    # Compute confusion metrics
    mean_similarity = np.mean(similarities)
    max_similarity = np.max(similarities)
    min_similarity = np.min(similarities)
    std_similarity = np.std(similarities)
    
    # Compute confusion rate at different thresholds
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    confusion_rates = {}
    
    for threshold in thresholds:
        confusion_rate = np.mean(similarities >= threshold)
        confusion_rates[f'confusion_rate_threshold_{threshold}'] = float(confusion_rate)
    
    return {
        'mean_similarity': float(mean_similarity),
        'max_similarity': float(max_similarity),
        'min_similarity': float(min_similarity),
        'std_similarity': float(std_similarity),
        'confusion_rates': confusion_rates
    }


def create_similarity_plots(
    same_person_scores: List[float],
    different_person_scores: List[float],
    model_name: str,
    save_path: Optional[str] = None
) -> Dict[str, str]:
    """
    Create similarity distribution plots.
    
    Args:
        same_person_scores: Similarity scores for same person pairs
        different_person_scores: Similarity scores for different person pairs
        model_name: Name of the model for plot titles
        save_path: Directory to save plots
        
    Returns:
        Dictionary mapping plot names to file paths
    """
    plot_paths = {}
    
    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Similarity Distributions - {model_name}', fontsize=16)
    
    # Plot 1: Histogram of similarity scores
    axes[0, 0].hist(same_person_scores, bins=50, alpha=0.7, label='Same Person', density=True)
    axes[0, 0].hist(different_person_scores, bins=50, alpha=0.7, label='Different Person', density=True)
    axes[0, 0].set_xlabel('Similarity Score')
    axes[0, 0].set_ylabel('Density')
    axes[0, 0].set_title('Similarity Score Distributions')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: ROC Curve
    all_scores = np.concatenate([same_person_scores, different_person_scores])
    all_labels = np.concatenate([np.ones_like(same_person_scores), np.zeros_like(different_person_scores)])
    
    fpr, tpr, _ = roc_curve(all_labels, all_scores)
    roc_auc = auc(fpr, tpr)
    
    axes[0, 1].plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    axes[0, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curve')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(all_labels, all_scores)
    pr_auc = auc(recall, precision)
    
    axes[1, 0].plot(recall, precision, linewidth=2, label=f'PR Curve (AUC = {pr_auc:.3f})')
    axes[1, 0].set_xlabel('Recall')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].set_title('Precision-Recall Curve')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Box plot
    data_to_plot = [same_person_scores, different_person_scores]
    labels = ['Same Person', 'Different Person']
    axes[1, 1].boxplot(data_to_plot, labels=labels)
    axes[1, 1].set_ylabel('Similarity Score')
    axes[1, 1].set_title('Similarity Score Box Plots')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plot_path = f"{save_path}/similarity_distributions_{model_name.lower().replace(' ', '_')}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plot_paths['similarity_distributions'] = plot_path
    
    plt.show()
    
    return plot_paths
