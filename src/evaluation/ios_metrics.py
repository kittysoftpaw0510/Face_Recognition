"""
iOS-Specific Evaluation Metrics

This module provides evaluation metrics specifically designed for iOS deployment
assessment of face recognition models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class iOSEvaluationMetrics:
    """Evaluation metrics specifically for iOS deployment assessment."""
    
    def __init__(self, output_dir: str = "outputs/evaluation"):
        """
        Initialize iOS evaluation metrics.
        
        Args:
            output_dir: Directory to save evaluation outputs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def compute_retrieval_metrics(
        self, 
        similarities: np.ndarray, 
        labels: np.ndarray,
        top_k_values: List[int] = [10, 25, 50, 100]
    ) -> Dict[str, float]:
        """
        Compute retrieval metrics for face recognition.
        
        Args:
            similarities: Similarity scores matrix
            labels: Ground truth labels
            top_k_values: List of k values for top-k metrics
            
        Returns:
            Dictionary with retrieval metrics
        """
        metrics = {}
        
        # Sort by similarity (descending)
        sorted_indices = np.argsort(-similarities, axis=1)
        
        for k in top_k_values:
            precisions = []
            recalls = []
            
            for i, query_label in enumerate(labels):
                # Get top-k predictions
                top_k_indices = sorted_indices[i, :k]
                top_k_labels = labels[top_k_indices]
                
                # Compute precision and recall
                relevant = np.sum(top_k_labels == query_label)
                total_relevant = np.sum(labels == query_label) - 1  # Exclude query itself
                
                precision = relevant / k if k > 0 else 0
                recall = relevant / total_relevant if total_relevant > 0 else 0
                
                precisions.append(precision)
                recalls.append(recall)
            
            metrics[f'precision@{k}'] = np.mean(precisions)
            metrics[f'recall@{k}'] = np.mean(recalls)
        
        # Compute mAP
        metrics['mAP'] = self._compute_map(similarities, labels)
        
        return metrics
    
    def compute_fpr_tpr_metrics(
        self, 
        similarities: np.ndarray, 
        labels: np.ndarray,
        fpr_targets: List[float] = [1e-3, 1e-4]
    ) -> Dict[str, float]:
        """
        Compute TPR at specific FPR targets.
        
        Args:
            similarities: Similarity scores
            labels: Binary labels (1 for same person, 0 for different)
            fpr_targets: Target FPR values
            
        Returns:
            Dictionary with TPR@FPR metrics
        """
        fpr, tpr, thresholds = roc_curve(labels, similarities)
        
        metrics = {}
        for fpr_target in fpr_targets:
            # Find TPR at target FPR
            idx = np.where(fpr <= fpr_target)[0]
            if len(idx) > 0:
                tpr_at_fpr = tpr[idx[-1]]
                threshold_at_fpr = thresholds[idx[-1]]
            else:
                tpr_at_fpr = 0.0
                threshold_at_fpr = 1.0
            
            metrics[f'TPR@FPR={fpr_target}'] = tpr_at_fpr
            metrics[f'threshold@FPR={fpr_target}'] = threshold_at_fpr
        
        # Also compute AUC
        metrics['AUC'] = auc(fpr, tpr)
        
        return metrics
    
    def analyze_similarity_distributions(
        self, 
        same_person_scores: np.ndarray,
        different_person_scores: np.ndarray,
        model_name: str
    ) -> Dict[str, Any]:
        """
        Analyze similarity score distributions for threshold selection.
        
        Args:
            same_person_scores: Similarity scores for same person pairs
            different_person_scores: Similarity scores for different person pairs
            model_name: Name of the model for plotting
            
        Returns:
            Dictionary with distribution analysis results
        """
        # Compute statistics
        same_stats = {
            'mean': np.mean(same_person_scores),
            'std': np.std(same_person_scores),
            'median': np.median(same_person_scores),
            'q25': np.percentile(same_person_scores, 25),
            'q75': np.percentile(same_person_scores, 75)
        }
        
        diff_stats = {
            'mean': np.mean(different_person_scores),
            'std': np.std(different_person_scores),
            'median': np.median(different_person_scores),
            'q25': np.percentile(different_person_scores, 25),
            'q75': np.percentile(different_person_scores, 75)
        }
        
        # Find optimal threshold using various methods
        optimal_thresholds = self._find_optimal_thresholds(
            same_person_scores, different_person_scores
        )
        
        # Create distribution plot
        self._plot_similarity_distributions(
            same_person_scores, different_person_scores, model_name
        )
        
        return {
            'same_person_stats': same_stats,
            'different_person_stats': diff_stats,
            'optimal_thresholds': optimal_thresholds,
            'separation_quality': same_stats['mean'] - diff_stats['mean']
        }
    
    def evaluate_child_adult_confusion(
        self, 
        embeddings: np.ndarray,
        person_ids: List[str],
        age_groups: List[str],  # 'child' or 'adult'
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Evaluate child-adult confusion rate.
        
        Args:
            embeddings: Face embeddings
            person_ids: Person identifiers
            age_groups: Age group labels ('child' or 'adult')
            threshold: Similarity threshold for matching
            
        Returns:
            Dictionary with child-adult confusion metrics
        """
        confusion_matrix = {'child_as_adult': 0, 'adult_as_child': 0, 'total_comparisons': 0}
        
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                # Skip same person comparisons
                if person_ids[i] == person_ids[j]:
                    continue
                
                # Compute similarity
                similarity = np.dot(embeddings[i], embeddings[j])
                
                # Check if they would be considered a match
                if similarity > threshold:
                    confusion_matrix['total_comparisons'] += 1
                    
                    # Check for child-adult confusion
                    if age_groups[i] == 'child' and age_groups[j] == 'adult':
                        confusion_matrix['child_as_adult'] += 1
                    elif age_groups[i] == 'adult' and age_groups[j] == 'child':
                        confusion_matrix['adult_as_child'] += 1
        
        # Compute confusion rates
        total = confusion_matrix['total_comparisons']
        if total > 0:
            child_adult_confusion_rate = (
                confusion_matrix['child_as_adult'] + confusion_matrix['adult_as_child']
            ) / total
        else:
            child_adult_confusion_rate = 0.0
        
        return {
            'child_adult_confusion_rate': child_adult_confusion_rate,
            'child_as_adult_count': confusion_matrix['child_as_adult'],
            'adult_as_child_count': confusion_matrix['adult_as_child'],
            'total_false_matches': confusion_matrix['total_comparisons']
        }
    
    def estimate_ios_performance(
        self,
        desktop_latency_ms: float,
        desktop_memory_mb: float,
        model_size_mb: float,
        target_latency_ms: float = 100,
        target_memory_mb: float = 100,
        target_model_size_mb: float = 50,
        cpu_multiplier: float = 2.5,
        memory_overhead: float = 1.3
    ) -> Dict[str, Any]:
        """
        Estimate iOS performance based on desktop measurements.

        Args:
            desktop_latency_ms: Desktop inference latency in milliseconds
            desktop_memory_mb: Desktop memory usage in MB
            model_size_mb: Model size in MB
            target_latency_ms: Target latency threshold (default: 100ms)
            target_memory_mb: Target memory threshold (default: 100MB)
            target_model_size_mb: Target model size threshold (default: 50MB)
            cpu_multiplier: CPU performance multiplier (default: 2.5 for iPhone 14)
            memory_overhead: Memory overhead multiplier (default: 1.3 for iOS)

        Returns:
            Dictionary with iOS performance estimates
        """
        # Use configurable multipliers instead of hardcoded values
        estimated_latency = desktop_latency_ms * cpu_multiplier
        estimated_memory = desktop_memory_mb * memory_overhead

        estimates = {
            'iphone14_latency_ms': estimated_latency,
            'iphone14_memory_mb': estimated_memory,
            'model_size_mb': model_size_mb,
            'memory_within_limits': estimated_memory < target_memory_mb,
            'latency_acceptable': estimated_latency < target_latency_ms,
            'deployment_feasibility': self._assess_deployment_feasibility(
                estimated_latency, estimated_memory, model_size_mb,
                target_latency_ms, target_memory_mb, target_model_size_mb
            )
        }

        return estimates

    def _assess_deployment_feasibility(
        self,
        latency_ms: float,
        memory_mb: float,
        model_size_mb: float,
        target_latency_ms: float,
        target_memory_mb: float,
        target_model_size_mb: float
    ) -> str:
        """Assess deployment feasibility based on multiple criteria."""
        score = 0

        # Latency score
        if latency_ms < target_latency_ms * 0.7:
            score += 3
        elif latency_ms < target_latency_ms:
            score += 2
        elif latency_ms < target_latency_ms * 1.5:
            score += 1

        # Memory score
        if memory_mb < target_memory_mb * 0.7:
            score += 3
        elif memory_mb < target_memory_mb:
            score += 2
        elif memory_mb < target_memory_mb * 1.5:
            score += 1

        # Model size score
        if model_size_mb < target_model_size_mb * 0.7:
            score += 3
        elif model_size_mb < target_model_size_mb:
            score += 2
        elif model_size_mb < target_model_size_mb * 1.5:
            score += 1

        # Convert score to feasibility rating
        if score >= 7:
            return 'high'
        elif score >= 4:
            return 'medium'
        else:
            return 'low'
    
    def _compute_map(self, similarities: np.ndarray, labels: np.ndarray) -> float:
        """Compute mean Average Precision."""
        aps = []
        
        for i, query_label in enumerate(labels):
            # Get similarities for this query
            query_sims = similarities[i]
            
            # Create binary relevance labels
            relevance = (labels == query_label).astype(int)
            relevance[i] = 0  # Exclude query itself
            
            # Sort by similarity
            sorted_indices = np.argsort(-query_sims)
            sorted_relevance = relevance[sorted_indices]
            
            # Compute average precision
            ap = self._average_precision(sorted_relevance)
            aps.append(ap)
        
        return np.mean(aps)
    
    def _average_precision(self, relevance: np.ndarray) -> float:
        """Compute average precision for a single query."""
        precisions = []
        num_relevant = 0
        
        for i, rel in enumerate(relevance):
            if rel == 1:
                num_relevant += 1
                precision = num_relevant / (i + 1)
                precisions.append(precision)
        
        return np.mean(precisions) if precisions else 0.0
    
    def _find_optimal_thresholds(
        self, 
        same_scores: np.ndarray, 
        diff_scores: np.ndarray
    ) -> Dict[str, float]:
        """Find optimal thresholds using various methods."""
        # Method 1: Maximize F1 score
        all_scores = np.concatenate([same_scores, diff_scores])
        all_labels = np.concatenate([np.ones(len(same_scores)), np.zeros(len(diff_scores))])
        
        precision, recall, thresholds = precision_recall_curve(all_labels, all_scores)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        best_f1_idx = np.argmax(f1_scores)
        
        # Method 2: Equal Error Rate (EER)
        fpr, tpr, roc_thresholds = roc_curve(all_labels, all_scores)
        eer_idx = np.argmin(np.abs(fpr - (1 - tpr)))
        
        # Method 3: Youden's J statistic
        j_scores = tpr - fpr
        youden_idx = np.argmax(j_scores)
        
        return {
            'max_f1': thresholds[best_f1_idx] if best_f1_idx < len(thresholds) else 0.5,
            'eer': roc_thresholds[eer_idx],
            'youden': roc_thresholds[youden_idx],
            'mean_same_person': np.mean(same_scores),
            'mean_different_person': np.mean(diff_scores)
        }
    
    def _plot_similarity_distributions(
        self, 
        same_scores: np.ndarray, 
        diff_scores: np.ndarray, 
        model_name: str
    ):
        """Plot similarity score distributions."""
        plt.figure(figsize=(10, 6))
        
        plt.hist(diff_scores, bins=50, alpha=0.7, label='Different Person', color='red', density=True)
        plt.hist(same_scores, bins=50, alpha=0.7, label='Same Person', color='blue', density=True)
        
        plt.xlabel('Similarity Score')
        plt.ylabel('Density')
        plt.title(f'Similarity Score Distributions - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Save plot
        plt.savefig(self.output_dir / f'{model_name}_similarity_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
