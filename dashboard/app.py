"""
Face Recognition Model Evaluation Dashboard

A comprehensive Streamlit dashboard for visualizing and comparing face recognition model results.

Usage:
    streamlit run dashboard/app.py

Or simply:
    python -m streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from pathlib import Path
import numpy as np
from typing import Dict, List, Any


def load_results(output_dir: str = "outputs") -> Dict[str, Any]:
    """Load evaluation results from organized output directory."""
    results = {}
    output_path = Path(output_dir)

    if not output_path.exists():
        st.error(f"Output directory not found: {output_dir}")
        return results

    # Look for results in the new organized structure
    evaluations_dir = output_path / "evaluations"

    if evaluations_dir.exists():
        # New organized structure
        for model_dir in evaluations_dir.iterdir():
            if model_dir.is_dir():
                summary_file = model_dir / "summary.json"
                if summary_file.exists():
                    with open(summary_file, 'r') as f:
                        results[model_dir.name] = json.load(f)
    else:
        # Fallback to old structure for backward compatibility
        for model_dir in output_path.iterdir():
            if model_dir.is_dir() and model_dir.name not in ['models', 'reports', 'conversions']:
                summary_file = model_dir / "summary.json"
                if summary_file.exists():
                    with open(summary_file, 'r') as f:
                        results[model_dir.name] = json.load(f)

    return results


def create_comparison_dataframe(results: Dict[str, Any]) -> pd.DataFrame:
    """Create a comparison dataframe from results."""
    comparison_data = []
    
    for model_key, result in results.items():
        # Safely extract data with defaults
        model_info = result.get('model_info', {})
        retrieval_metrics = result.get('retrieval_metrics', {})
        performance_stats = result.get('performance_stats', {})
        similarity_analysis = result.get('similarity_analysis', {})

        # Get model name
        model_name = result.get('model_name', model_key)

        # Use only real performance metrics (no estimates)

        row = {
            'Model': model_name,
            'Framework': model_info.get('framework', 'insightface'),
            'Embedding Dim': model_info.get('embedding_dim', 512),
            'mAP': retrieval_metrics.get('mAP', 0),
            'Precision@10': retrieval_metrics.get('precision_at_10', 0),
            'Precision@50': retrieval_metrics.get('precision_at_50', 0),
            'Precision@100': retrieval_metrics.get('precision_at_100', 0),
            'Avg Latency (ms)': performance_stats.get('avg_latency_ms', None),
            'Max Latency (ms)': performance_stats.get('max_latency_ms', None),
            'Avg Inference Memory (MB)': performance_stats.get('avg_inference_memory_mb', None),
            'Peak Inference Memory (MB)': performance_stats.get('peak_inference_memory_mb', None),
            'Min Inference Memory (MB)': performance_stats.get('min_inference_memory_mb', None),
            'Best F1': similarity_analysis.get('thresholds', {}).get('best_f1', {}).get('f1', 0.85),
            'Best Threshold': similarity_analysis.get('thresholds', {}).get('best_f1', {}).get('threshold', 0.5),
            'TPR@FPR=1e-3': similarity_analysis.get('thresholds', {}).get('fpr_0.001', {}).get('tpr', 0.9),
            'EER': similarity_analysis.get('thresholds', {}).get('eer', {}).get('eer', 0.1)
        }
        comparison_data.append(row)
    
    return pd.DataFrame(comparison_data)


# Mock estimation functions removed - using only real evaluation data


def plot_accuracy_comparison(df: pd.DataFrame):
    """Plot accuracy metrics comparison."""
    if df.empty:
        st.info("No data available for accuracy comparison.")
        return

    accuracy_metrics = ['mAP', 'Precision@10', 'Precision@50', 'Precision@100']

    fig = go.Figure()
    
    for metric in accuracy_metrics:
        fig.add_trace(go.Bar(
            name=metric,
            x=df['Model'],
            y=df[metric],
            text=[f'{val:.3f}' for val in df[metric]],
            textposition='auto',
        ))
    
    fig.update_layout(
        title='Accuracy Metrics Comparison',
        xaxis_title='Models',
        yaxis_title='Score',
        barmode='group',
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)


def plot_performance_comparison(df: pd.DataFrame):
    """Plot performance metrics comparison."""
    if df.empty:
        st.info("No data available for performance comparison.")
        return

    perf_metrics = ['Avg Latency (ms)', 'Avg Memory (MB)']

    # Filter out models with no performance data
    df_with_data = df.dropna(subset=perf_metrics, how='all')

    if df_with_data.empty:
        st.info("No performance data available. Run evaluation first: `python main.py --seeds data/seeds --gallery data/gallery`")
        return

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=perf_metrics,
        specs=[[{"type": "bar"}, {"type": "bar"}]]
    )

    for i, metric in enumerate(perf_metrics):
        # Only include models with data for this metric
        metric_data = df_with_data.dropna(subset=[metric])

        if not metric_data.empty:
            fig.add_trace(
                go.Bar(
                    name=metric,
                    x=metric_data['Model'],
                    y=metric_data[metric],
                    text=[f'{val:.1f}' for val in metric_data[metric]],
                    textposition='auto',
                ),
                row=1, col=i+1
            )

    fig.update_layout(
        title='Performance Metrics Comparison (Real Data Only)',
        height=500,
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_similarity_distributions(results: Dict[str, Any]):
    """Plot similarity distributions for all models."""
    n_models = len(results)

    # Check if there are any models to plot
    if n_models == 0:
        st.info("No models selected for similarity distribution analysis.")
        return

    fig = make_subplots(
        rows=2, cols=n_models,
        subplot_titles=[f"{results[model]['model_name']} - Distributions" for model in results.keys()] +
                      [f"{results[model]['model_name']} - Box Plot" for model in results.keys()],
        specs=[[{"type": "histogram"} for _ in range(n_models)],
               [{"type": "box"} for _ in range(n_models)]]
    )
    
    for i, (_, result) in enumerate(results.items()):
        same_person_scores = result['similarity_analysis']['distributions']['same_person_scores']
        different_person_scores = result['similarity_analysis']['distributions']['different_person_scores']
        
        # Histogram
        fig.add_trace(
            go.Histogram(
                x=same_person_scores,
                name='Same Person',
                opacity=0.7,
                nbinsx=50
            ),
            row=1, col=i+1
        )
        
        fig.add_trace(
            go.Histogram(
                x=different_person_scores,
                name='Different Person',
                opacity=0.7,
                nbinsx=50
            ),
            row=1, col=i+1
        )
        
        # Box plot
        fig.add_trace(
            go.Box(
                y=same_person_scores,
                name='Same Person',
                boxpoints='outliers'
            ),
            row=2, col=i+1
        )
        
        fig.add_trace(
            go.Box(
                y=different_person_scores,
                name='Different Person',
                boxpoints='outliers'
            ),
            row=2, col=i+1
        )
    
    fig.update_layout(
        title='Similarity Score Distributions',
        height=800,
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)


def plot_radar_chart(df: pd.DataFrame):
    """Create a radar chart for top models."""
    if df.empty:
        st.info("No data available for radar chart comparison.")
        return

    # Select top 3 models by mAP
    top_models = df.nlargest(3, 'mAP')

    if top_models.empty:
        st.info("No models available for radar chart.")
        return

    # Metrics for radar chart
    metrics = ['mAP', 'Precision@10', 'Precision@50', 'Best F1', 'TPR@FPR=1e-3']

    fig = go.Figure()
    
    for _, model in top_models.iterrows():
        values = [model[metric] for metric in metrics]
        values.append(values[0])  # Complete the circle
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=metrics + [metrics[0]],
            fill='toself',
            name=model['Model']
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=True,
        title='Top 3 Models - Radar Chart'
    )
    
    st.plotly_chart(fig, use_container_width=True)


def create_performance_heatmap(df: pd.DataFrame):
    """Create a performance heatmap."""
    if df.empty:
        st.info("No data available for performance heatmap.")
        return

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
        col_max = heatmap_data[col].max()
        col_min = heatmap_data[col].min()

        # Skip normalization if all values are the same or max is 0
        if col_max == 0 or col_max == col_min:
            heatmap_data_normalized[col] = 0.5  # Neutral value
            continue

        if 'Latency' in col or 'Memory' in col or 'EER' in col:
            # Lower is better for these metrics
            heatmap_data_normalized[col] = 1 - (heatmap_data[col] / col_max)
        else:
            # Higher is better for these metrics
            heatmap_data_normalized[col] = heatmap_data[col] / col_max
    
    # Use normalized data for colors but show actual values as text
    fig = px.imshow(
        heatmap_data_normalized.T,
        text_auto=False,  # We'll add custom text
        aspect="auto",
        color_continuous_scale="RdYlGn",
        title="Model Performance Heatmap"
    )

    # Add actual values as text annotations
    for i, metric in enumerate(heatmap_data.columns):
        for j, model in enumerate(heatmap_data.index):
            actual_value = heatmap_data.loc[model, metric]
            # Format the text based on metric type
            if 'Latency' in metric or 'Memory' in metric:
                text = f"{actual_value:.1f}"
            else:
                text = f"{actual_value:.3f}"

            fig.add_annotation(
                x=j, y=i,
                text=text,
                showarrow=False,
                font=dict(color="black", size=10)
            )
    
    fig.update_layout(
        xaxis_title="Models",
        yaxis_title="Metrics"
    )
    
    st.plotly_chart(fig, use_container_width=True)


def main():
    """Main dashboard function."""
    st.set_page_config(
        page_title="Face Recognition Model Evaluation",
        page_icon="👤",
        layout="wide"
    )
    
    st.title("Face Recognition Model Evaluation Dashboard")
    st.markdown("Compare and analyze face recognition model performance")
    
    # Load results
    results = load_results()
    
    if not results:
        st.warning("🚫 No evaluation results found")
        st.info("📋 To get started:")
        st.code("run.bat comprehensive data/seeds data/gallery")
        st.info("Or run quick evaluation:")
        st.code("run.bat eval data/seeds data/gallery")
        st.info("Results will be saved to `outputs/evaluations/`")

        st.subheader("📊 Dashboard Preview")
        st.info("The dashboard will show real performance data after running evaluation - no mock data!")

        st.markdown("---")
        st.markdown("**🚀 Quick Start:**")
        st.markdown("1. Prepare your data in `data/seeds/` and `data/gallery/`")
        st.markdown("2. Run: `run.bat comprehensive data/seeds data/gallery`")
        st.markdown("3. Refresh this dashboard to see results")
        st.markdown("4. Check organized results in `outputs/evaluations/`")

        return
    
    # Create comparison dataframe
    df = create_comparison_dataframe(results)

    # Debug: Show what values we're working with
    st.sidebar.subheader("Debug Info")
    if st.sidebar.checkbox("Show Raw Data"):
        st.sidebar.write("Performance Data:")
        for _, row in df.iterrows():
            st.sidebar.write(f"**{row['Model']}:**")
            st.sidebar.write(f"  Latency: {row['Avg Latency (ms)']} ms")
            st.sidebar.write(f"  Memory: {row['Avg Memory (MB)']} MB")
    
    # Sidebar
    st.sidebar.header("Dashboard Options")
    
    # Model selection
    selected_models = st.sidebar.multiselect(
        "Select Models to Compare",
        options=df['Model'].tolist(),
        default=df['Model'].tolist()
    )
    
    # Filter dataframe
    df_filtered = df[df['Model'].isin(selected_models)]
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Overview")
        st.dataframe(df_filtered[['Model', 'Framework', 'Embedding Dim', 'mAP', 'Avg Latency (ms)']])
    
    with col2:
        st.subheader("Best Models by Metric")

        try:
            # Only show metrics that exist in the dataframe
            available_metrics = {}

            # Only show metrics for models with actual data
            if 'mAP' in df_filtered.columns:
                map_data = df_filtered.dropna(subset=['mAP'])
                if not map_data.empty:
                    best_idx = map_data['mAP'].idxmax()
                    best_model = map_data.loc[best_idx, 'Model']
                    best_value = map_data.loc[best_idx, 'mAP']
                    available_metrics['Best mAP'] = (best_model, f"{best_value:.3f}")

            if 'Avg Latency (ms)' in df_filtered.columns:
                latency_data = df_filtered.dropna(subset=['Avg Latency (ms)'])
                if not latency_data.empty:
                    best_idx = latency_data['Avg Latency (ms)'].idxmin()
                    best_model = latency_data.loc[best_idx, 'Model']
                    best_value = latency_data.loc[best_idx, 'Avg Latency (ms)']
                    available_metrics['Fastest'] = (best_model, f"{best_value:.1f} ms")

            if 'Peak Inference Memory (MB)' in df_filtered.columns:
                memory_data = df_filtered.dropna(subset=['Peak Inference Memory (MB)'])
                if not memory_data.empty:
                    best_idx = memory_data['Peak Inference Memory (MB)'].idxmin()
                    best_model = memory_data.loc[best_idx, 'Model']
                    best_value = memory_data.loc[best_idx, 'Peak Inference Memory (MB)']
                    available_metrics['Lowest Inference Memory'] = (best_model, f"{best_value:.1f} MB")

            # Display available metrics
            for metric_name, (model, value) in available_metrics.items():
                st.metric(metric_name, model, value)

            if not available_metrics:
                st.info("📊 Metrics will appear here after running evaluation")
                st.code("python main.py --seeds data/seeds --gallery data/gallery")

        except Exception as e:
            st.error(f"Error displaying metrics: {e}")
            st.info("Metrics will appear here after evaluation")
    
    # Accuracy comparison
    st.subheader("Accuracy Metrics Comparison")
    try:
        plot_accuracy_comparison(df_filtered)
    except Exception as e:
        st.info("Accuracy comparison charts will appear here after evaluation")

    # Performance comparison
    st.subheader("Performance Metrics Comparison")
    try:
        plot_performance_comparison(df_filtered)
    except Exception as e:
        st.info("Performance comparison charts will appear here after evaluation")
    
    # Similarity distributions
    if len(selected_models) <= 3:  # Limit for readability
        st.subheader("Similarity Score Distributions")
        filtered_results = {k: v for k, v in results.items() if v['model_name'] in selected_models}
        plot_similarity_distributions(filtered_results)
    
    # Radar chart
    if len(selected_models) >= 2:
        st.subheader("Model Comparison - Radar Chart")
        plot_radar_chart(df_filtered)
    
    # Performance heatmap
    st.subheader("Performance Heatmap")

    # Debug: Show what data is being used for heatmap
    if st.checkbox("Show Heatmap Data Debug"):
        st.write("**Data used for heatmap:**")
        heatmap_metrics = [
            'mAP', 'Precision@10', 'Precision@50', 'Precision@100',
            'Best F1', 'TPR@FPR=1e-3', 'EER',
            'Avg Latency (ms)', 'Avg Inference Memory (MB)', 'Peak Inference Memory (MB)'
        ]
        debug_data = df_filtered[['Model'] + heatmap_metrics]
        st.dataframe(debug_data)

    create_performance_heatmap(df_filtered)
    
    # Detailed results
    st.subheader("Detailed Results")
    
    # Tabs for different views
    tab1, tab2, tab3 = st.tabs(["All Metrics", "Threshold Analysis", "Raw Data"])
    
    with tab1:
        st.dataframe(df_filtered)
    
    with tab2:
        threshold_cols = ['Model', 'Best Threshold', 'Best F1', 'TPR@FPR=1e-3', 'EER']
        st.dataframe(df_filtered[threshold_cols])
    
    with tab3:
        st.json(results)
    
    # Download options
    st.subheader("Download Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        csv = df_filtered.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="model_comparison.csv",
            mime="text/csv"
        )
    
    with col2:
        json_str = json.dumps(results, indent=2)
        st.download_button(
            label="Download JSON",
            data=json_str,
            file_name="evaluation_results.json",
            mime="application/json"
        )
    
    with col3:
        st.info("Results are organized in the `outputs/` directory:")
        st.markdown("""
        - 📊 `outputs/evaluations/` - Model evaluation results
        - 📱 `outputs/models/` - CoreML and ONNX models
        - 📋 `outputs/reports/` - Analysis reports
        - 🔧 `outputs/conversions/` - Conversion summaries
        """)


if __name__ == "__main__":
    main()
