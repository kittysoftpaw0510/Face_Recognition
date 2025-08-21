"""
Visualization Utilities

This module provides utilities for creating comparison tables, plots,
and other visualizations for face recognition evaluation results.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional
import numpy as np


def create_comparison_table(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """
    Create a comparison table from evaluation results.
    
    Args:
        results: Dictionary of model results
        
    Returns:
        DataFrame with comparison metrics
    """
    comparison_data = []
    
    for model_key, result in results.items():
        row = {
            'Model': result['model_name'],
            'Framework': result['model_info']['framework'],
            'Embedding Dim': result['model_info']['embedding_dim'],
            'mAP': result['retrieval_metrics'].get('mAP', 0),
            'Precision@10': result['retrieval_metrics'].get('precision_at_10', 0),
            'Precision@50': result['retrieval_metrics'].get('precision_at_50', 0),
            'Precision@100': result['retrieval_metrics'].get('precision_at_100', 0),
            'Avg Latency (ms)': result['performance_stats'].get('avg_latency_ms', 0),
            'Max Latency (ms)': result['performance_stats'].get('max_latency_ms', 0),
            'Avg Memory (MB)': result['performance_stats'].get('avg_memory_mb', 0),
            'Max Memory (MB)': result['performance_stats'].get('max_memory_mb', 0),
            'Best F1': result['similarity_analysis']['thresholds']['best_f1']['f1'],
            'Best Threshold': result['similarity_analysis']['thresholds']['best_f1']['threshold'],
            'TPR@FPR=1e-3': result['similarity_analysis']['thresholds']['fpr_0.001']['tpr'],
            'EER': result['similarity_analysis']['thresholds']['eer']['eer']
        }
        comparison_data.append(row)
    
    return pd.DataFrame(comparison_data)


def plot_model_comparison(
    results: Dict[str, Dict[str, Any]],
    metrics: List[str] = ['mAP', 'Precision@10', 'Precision@50', 'Avg Latency (ms)'],
    save_path: Optional[str] = None
) -> None:
    """
    Create comparison plots for multiple models.
    
    Args:
        results: Dictionary of model results
        metrics: List of metrics to plot
        save_path: Path to save the plot
    """
    df = create_comparison_table(results)
    
    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Face Recognition Model Comparison', fontsize=16)
    
    # Plot 1: Accuracy metrics
    accuracy_metrics = ['mAP', 'Precision@10', 'Precision@50']
    accuracy_data = df[['Model'] + accuracy_metrics].set_index('Model')
    accuracy_data.plot(kind='bar', ax=axes[0, 0], rot=45)
    axes[0, 0].set_title('Accuracy Metrics')
    axes[0, 0].set_ylabel('Score')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Performance metrics
    perf_metrics = ['Avg Latency (ms)', 'Avg Memory (MB)']
    perf_data = df[['Model'] + perf_metrics].set_index('Model')
    perf_data.plot(kind='bar', ax=axes[0, 1], rot=45)
    axes[0, 1].set_title('Performance Metrics')
    axes[0, 1].set_ylabel('Value')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Threshold analysis
    threshold_metrics = ['Best Threshold', 'TPR@FPR=1e-3', 'EER']
    threshold_data = df[['Model'] + threshold_metrics].set_index('Model')
    threshold_data.plot(kind='bar', ax=axes[1, 0], rot=45)
    axes[1, 0].set_title('Threshold Analysis')
    axes[1, 0].set_ylabel('Value')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Radar chart for top models
    top_models = df.nlargest(3, 'mAP')['Model'].tolist()
    radar_metrics = ['mAP', 'Precision@10', 'Precision@50', 'Best F1', 'TPR@FPR=1e-3']
    
    # Normalize metrics for radar chart
    radar_data = df[df['Model'].isin(top_models)][['Model'] + radar_metrics].set_index('Model')
    radar_data_normalized = radar_data / radar_data.max()
    
    angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    for i, model in enumerate(top_models):
        values = radar_data_normalized.loc[model].tolist()
        values += values[:1]  # Complete the circle
        axes[1, 1].plot(angles, values, 'o-', linewidth=2, label=model)
        axes[1, 1].fill(angles, values, alpha=0.25)
    
    axes[1, 1].set_xticks(angles[:-1])
    axes[1, 1].set_xticklabels(radar_metrics)
    axes[1, 1].set_title('Top 3 Models - Radar Chart')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def create_performance_heatmap(
    results: Dict[str, Dict[str, Any]],
    save_path: Optional[str] = None
) -> None:
    """
    Create a performance heatmap comparing models across different metrics.
    
    Args:
        results: Dictionary of model results
        save_path: Path to save the heatmap
    """
    df = create_comparison_table(results)
    
    # Select metrics for heatmap
    heatmap_metrics = [
        'mAP', 'Precision@10', 'Precision@50', 'Precision@100',
        'Best F1', 'TPR@FPR=1e-3', 'EER',
        'Avg Latency (ms)', 'Avg Inference Memory (MB)', 'Peak Inference Memory (MB)'
    ]
    
    # Create heatmap data
    heatmap_data = df[['Model'] + heatmap_metrics].set_index('Model')
    
    # Normalize data for better visualization
    heatmap_data_normalized = heatmap_data.copy()
    for col in heatmap_data.columns:
        if 'Latency' in col or 'Memory' in col or 'EER' in col:
            # Lower is better for these metrics
            heatmap_data_normalized[col] = 1 - (heatmap_data[col] / heatmap_data[col].max())
        else:
            # Higher is better for these metrics
            heatmap_data_normalized[col] = heatmap_data[col] / heatmap_data[col].max()
    
    # Create heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        heatmap_data_normalized.T,
        annot=heatmap_data.round(4),
        fmt='.4f',
        cmap='RdYlGn',
        center=0.5,
        cbar_kws={'label': 'Normalized Score (Higher is Better)'}
    )
    plt.title('Model Performance Heatmap')
    plt.xlabel('Models')
    plt.ylabel('Metrics')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_similarity_distributions_comparison(
    results: Dict[str, Dict[str, Any]],
    save_path: Optional[str] = None
) -> None:
    """
    Create comparison plots for similarity distributions across models.
    
    Args:
        results: Dictionary of model results
        save_path: Path to save the plots
    """
    n_models = len(results)
    fig, axes = plt.subplots(2, n_models, figsize=(5*n_models, 10))
    if n_models == 1:
        axes = axes.reshape(2, 1)
    
    for i, (model_key, result) in enumerate(results.items()):
        model_name = result['model_name']
        same_person_scores = result['similarity_analysis']['distributions']['same_person_scores']
        different_person_scores = result['similarity_analysis']['distributions']['different_person_scores']
        
        # Plot 1: Histogram
        axes[0, i].hist(same_person_scores, bins=50, alpha=0.7, label='Same Person', density=True)
        axes[0, i].hist(different_person_scores, bins=50, alpha=0.7, label='Different Person', density=True)
        axes[0, i].set_xlabel('Similarity Score')
        axes[0, i].set_ylabel('Density')
        axes[0, i].set_title(f'{model_name}\nSimilarity Distributions')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)
        
        # Plot 2: Box plot
        data_to_plot = [same_person_scores, different_person_scores]
        labels = ['Same Person', 'Different Person']
        axes[1, i].boxplot(data_to_plot, labels=labels)
        axes[1, i].set_ylabel('Similarity Score')
        axes[1, i].set_title(f'{model_name}\nScore Distributions')
        axes[1, i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def create_summary_report(
    results: Dict[str, Dict[str, Any]],
    save_path: Optional[str] = None
) -> str:
    """
    Create a text summary report of the evaluation results.
    
    Args:
        results: Dictionary of model results
        save_path: Path to save the report
        
    Returns:
        Summary report as string
    """
    df = create_comparison_table(results)
    
    report = []
    report.append("=" * 60)
    report.append("FACE RECOGNITION MODEL EVALUATION SUMMARY")
    report.append("=" * 60)
    report.append("")
    
    # Overall statistics
    report.append("OVERALL STATISTICS:")
    report.append(f"  Number of models evaluated: {len(results)}")
    report.append(f"  Models: {', '.join(df['Model'].tolist())}")
    report.append("")
    
    # Best model by different metrics
    report.append("BEST MODELS BY METRIC:")
    best_metrics = {
        'mAP': df.loc[df['mAP'].idxmax(), 'Model'],
        'Precision@10': df.loc[df['Precision@10'].idxmax(), 'Model'],
        'Precision@50': df.loc[df['Precision@50'].idxmax(), 'Model'],
        'Best F1': df.loc[df['Best F1'].idxmax(), 'Model'],
        'Fastest': df.loc[df['Avg Latency (ms)'].idxmin(), 'Model'],
        'Most Memory Efficient': df.loc[df['Avg Memory (MB)'].idxmin(), 'Model']
    }
    
    for metric, model in best_metrics.items():
        value = df[df['Model'] == model][metric].iloc[0]
        report.append(f"  {metric}: {model} ({value:.4f})")
    
    report.append("")
    
    # Detailed results table
    report.append("DETAILED RESULTS:")
    report.append(df.to_string(index=False, float_format='%.4f'))
    report.append("")
    
    # Recommendations
    report.append("RECOMMENDATIONS:")
    
    # Best overall model
    best_overall = df.loc[df['mAP'].idxmax(), 'Model']
    report.append(f"  Best Overall Model: {best_overall}")
    
    # Best for mobile
    mobile_scores = df.copy()
    mobile_scores['mobile_score'] = (
        mobile_scores['mAP'] * 0.4 +
        mobile_scores['Precision@10'] * 0.3 +
        (1 - mobile_scores['Avg Latency (ms)'] / mobile_scores['Avg Latency (ms)'].max()) * 0.2 +
        (1 - mobile_scores['Avg Memory (MB)'] / mobile_scores['Avg Memory (MB)'].max()) * 0.1
    )
    best_mobile = mobile_scores.loc[mobile_scores['mobile_score'].idxmax(), 'Model']
    report.append(f"  Best for Mobile: {best_mobile}")
    
    # Best for accuracy
    accuracy_scores = df.copy()
    accuracy_scores['accuracy_score'] = (
        accuracy_scores['mAP'] * 0.4 +
        accuracy_scores['Precision@10'] * 0.3 +
        accuracy_scores['Precision@50'] * 0.2 +
        accuracy_scores['Best F1'] * 0.1
    )
    best_accuracy = accuracy_scores.loc[accuracy_scores['accuracy_score'].idxmax(), 'Model']
    report.append(f"  Best for Accuracy: {best_accuracy}")
    
    report.append("")
    report.append("=" * 60)
    
    report_text = "\n".join(report)
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(report_text)
    
    return report_text
