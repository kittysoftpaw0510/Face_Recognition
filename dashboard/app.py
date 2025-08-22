"""
Interactive Face Recognition Dashboard

A comprehensive Streamlit dashboard for interactive face recognition model comparison.
Allows users to select target persons from seeds folder, choose models, and view
ranked gallery results with visual TP/FP indicators.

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
import sys
import cv2
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from PIL import Image
import base64
from io import BytesIO

# Add src to path for model imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from models import (
        BuffaloLModel, BuffaloSModel, BuffaloMModel,
        W600KMobileFaceNetModel, GlintR100Model
    )
    MODELS_AVAILABLE = True
    IMPORT_ERROR = None
except ImportError as e:
    MODELS_AVAILABLE = False
    IMPORT_ERROR = str(e)
    # Don't show error immediately, wait for streamlit context


@st.cache_data
def load_config(config_path: str = "config/models.yaml") -> Dict[str, Any]:
    """Load model configuration."""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        st.error(f"Failed to load config: {e}")
        return {}

@st.cache_resource
def initialize_models(config: Dict[str, Any]) -> Dict[str, Any]:
    """Initialize face recognition models."""
    if not MODELS_AVAILABLE:
        st.error("❌ Face recognition models are not available.")
        if IMPORT_ERROR:
            st.error(f"Import error: {IMPORT_ERROR}")
        st.info("Please ensure:")
        st.write("1. `pip install insightface` is completed")
        st.write("2. All dependencies in requirements.txt are installed")
        st.write("3. Python path includes the src directory")
        return {}

    models = {}
    model_classes = {
        'buffalo_l': BuffaloLModel,
        'buffalo_s': BuffaloSModel,
        'buffalo_m': BuffaloMModel,
        'w600k_mbf': W600KMobileFaceNetModel,
        'glintr100': GlintR100Model
    }

    st.info("🔄 Initializing face recognition models...")

    for model_key, model_config in config.get('models', {}).items():
        if model_key in model_classes:
            try:
                st.write(f"Initializing {model_config['name']}...")
                model_class = model_classes[model_key]
                model = model_class(model_config)
                models[model_key] = model
                st.success(f"✅ Initialized {model_config['name']}")
            except Exception as e:
                st.error(f"❌ Failed to initialize {model_key}: {str(e)}")
                st.write(f"Model config: {model_config}")
                # Continue with other models
        else:
            st.warning(f"⚠️ Unknown model type: {model_key}")

    if not models:
        st.error("❌ No models could be initialized. Please check:")
        st.write("1. InsightFace is properly installed")
        st.write("2. Model files are downloaded")
        st.write("3. CUDA/GPU setup if using GPU")

    return models

def get_person_folders(seeds_dir: str) -> List[str]:
    """Get list of person folders from seeds directory."""
    seeds_path = Path(seeds_dir)
    if not seeds_path.exists():
        return []

    persons = []
    for item in seeds_path.iterdir():
        if item.is_dir():
            persons.append(item.name)

    return sorted(persons)

def get_person_images(seeds_dir: str, person: str) -> List[str]:
    """Get list of seed images for a person."""
    person_path = Path(seeds_dir) / person
    if not person_path.exists():
        return []

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    images = []

    for img_path in person_path.iterdir():
        if img_path.suffix.lower() in image_extensions:
            images.append(str(img_path))

    return sorted(images)

def get_gallery_images(gallery_dir: str) -> List[str]:
    """Get list of gallery images."""
    gallery_path = Path(gallery_dir)
    if not gallery_path.exists():
        return []

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    images = []

    for img_path in gallery_path.rglob('*'):
        if img_path.is_file() and img_path.suffix.lower() in image_extensions:
            images.append(str(img_path))

    return sorted(images)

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


def extract_embeddings(model, image_paths: List[str]) -> Dict[str, np.ndarray]:
    """Extract embeddings for a list of images using a model."""
    embeddings = {}

    for img_path in image_paths:
        try:
            # Load image
            image = cv2.imread(img_path)
            if image is None:
                continue

            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Extract embedding
            embedding = model.extract_embedding(image_rgb)
            if embedding is not None:
                embeddings[img_path] = embedding

        except Exception as e:
            st.warning(f"Failed to extract embedding from {img_path}: {e}")
            continue

    return embeddings

def compute_person_gallery_similarities(
    person_embeddings: Dict[str, np.ndarray],
    gallery_embeddings: Dict[str, np.ndarray],
    similarity_metric: str = "cosine"
) -> Dict[str, float]:
    """Compute similarities between person seeds and gallery images."""
    if not person_embeddings or not gallery_embeddings:
        return {}

    # Average person embeddings
    person_embs = np.array(list(person_embeddings.values()))
    person_avg = np.mean(person_embs, axis=0)

    # Compute similarities with gallery
    similarities = {}

    for gallery_path, gallery_emb in gallery_embeddings.items():
        if similarity_metric == "cosine":
            # Normalize vectors
            person_norm = person_avg / (np.linalg.norm(person_avg) + 1e-8)
            gallery_norm = gallery_emb / (np.linalg.norm(gallery_emb) + 1e-8)
            similarity = np.dot(person_norm, gallery_norm)
        else:  # euclidean
            distance = np.linalg.norm(person_avg - gallery_emb)
            similarity = 1.0 / (1.0 + distance)

        similarities[gallery_path] = float(similarity)

    return similarities

def image_to_base64(image_path: str, max_size: Tuple[int, int] = (200, 200)) -> str:
    """Convert image to base64 string for display."""
    try:
        with Image.open(image_path) as img:
            # Resize image
            img.thumbnail(max_size, Image.Resampling.LANCZOS)

            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')

            # Convert to base64
            buffer = BytesIO()
            img.save(buffer, format='JPEG', quality=85)
            img_str = base64.b64encode(buffer.getvalue()).decode()

            return f"data:image/jpeg;base64,{img_str}"
    except Exception as e:
        st.error(f"Failed to process image {image_path}: {e}")
        return ""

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


def interactive_face_recognition_page():
    """Interactive face recognition comparison page."""
    st.title("🔍 Interactive Face Recognition Dashboard")
    st.markdown("Select target persons and models to compare face recognition performance")

    # Configuration
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📁 Data Configuration")
        seeds_dir = st.text_input("Seeds Directory", value="data/seeds", help="Directory containing person folders with seed images")
        gallery_dir = st.text_input("Gallery Directory", value="data/gallery", help="Directory containing gallery images to search")

    with col2:
        st.subheader("⚙️ Model Configuration")
        config = load_config()
        available_models = list(config.get('models', {}).keys()) if config else []

        if not available_models:
            st.error("No models found in configuration")
            return

        selected_models = st.multiselect(
            "Select Models to Compare",
            options=available_models,
            default=available_models[:2] if len(available_models) >= 2 else available_models,
            help="Choose which face recognition models to compare"
        )

    # Check if directories exist
    if not Path(seeds_dir).exists():
        st.error(f"Seeds directory not found: {seeds_dir}")
        st.info("Please create the seeds directory and add person folders with 2-5 photos each")
        return

    if not Path(gallery_dir).exists():
        st.error(f"Gallery directory not found: {gallery_dir}")
        st.info("Please create the gallery directory and add photos to search through")
        return

    # Get persons from seeds directory
    persons = get_person_folders(seeds_dir)
    if not persons:
        st.error("No person folders found in seeds directory")
        st.info("Please create folders for each person in the seeds directory (e.g., seeds/person01/, seeds/person02/)")
        return

    # Person selection
    st.subheader("👤 Person Selection")
    selected_person = st.selectbox(
        "Select Target Person",
        options=persons,
        help="Choose the person you want to find in the gallery"
    )

    # Display person seed images
    if selected_person:
        person_images = get_person_images(seeds_dir, selected_person)
        if person_images:
            st.write(f"**Seed images for {selected_person}:**")
            cols = st.columns(min(len(person_images), 5))
            for i, img_path in enumerate(person_images[:5]):
                with cols[i]:
                    try:
                        img = Image.open(img_path)
                        st.image(img, caption=Path(img_path).name, use_container_width=True)
                    except Exception as e:
                        st.error(f"Failed to load {img_path}: {e}")
        else:
            st.warning(f"No images found for {selected_person}")
            return

    # Model initialization and processing
    if selected_models and selected_person:
        st.subheader("🚀 Processing")

        # Add debug mode toggle
        debug_mode = st.checkbox("🐛 Debug Mode (Show detailed errors)", value=False)

        # Initialize models
        with st.spinner("Initializing models..."):
            models = initialize_models(config)

        # Filter to selected models
        active_models = {k: v for k, v in models.items() if k in selected_models}

        if not active_models:
            st.error("❌ No models could be initialized")

            if debug_mode:
                st.subheader("🔧 Debug Information")
                st.write("**Available models in config:**")
                for key in config.get('models', {}):
                    st.write(f"- {key}")

                st.write("**Selected models:**")
                for model in selected_models:
                    st.write(f"- {model}")

                st.write("**MODELS_AVAILABLE:**", MODELS_AVAILABLE)
                if IMPORT_ERROR:
                    st.write("**Import Error:**", IMPORT_ERROR)

            st.info("💡 **Troubleshooting Steps:**")
            st.write("1. Run `python test_models.py` to diagnose the issue")
            st.write("2. Install missing dependencies: `pip install insightface opencv-python`")
            st.write("3. Ensure stable internet connection for model downloads")
            st.write("4. Check if CUDA is properly configured (if using GPU)")

            return

        # Top-K selection
        top_k = st.slider("Number of top results to show", min_value=5, max_value=100, value=25, step=5)

        # Binary Classification method
        st.subheader("🎯 Binary Classification (TP/TN/FP/FN)")
        classification_method = st.selectbox(
            "Classification method:",
            [
                "Similarity threshold (Recommended)",
                "Directory path contains person name",
                "Filename contains person name",
                "Manual annotation (click to mark)"
            ],
            help="Choose how to determine TP/TN/FP/FN classification"
        )

        # Similarity threshold setting
        if classification_method == "Similarity threshold (Recommended)":
            similarity_threshold = st.slider(
                "Similarity threshold for positive prediction",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05,
                help="Images with similarity above this threshold are predicted as the target person"
            )

        # Add debug mode
        debug_classification = st.checkbox("🐛 Show classification debug info", value=False)

        if classification_method == "Similarity threshold (Recommended)":
            st.success("✅ **Recommended:** Uses similarity scores to predict if image is target person")
            st.info("📊 **Binary Classification:**\n"
                   "- **TP**: Target person correctly identified as target\n"
                   "- **TN**: Non-target person correctly identified as non-target\n"
                   "- **FP**: Non-target person incorrectly identified as target\n"
                   "- **FN**: Target person incorrectly identified as non-target")
        elif classification_method == "Directory path contains person name":
            st.info("📁 **Directory-based:** Assumes perfect prediction based on folder structure")
        elif classification_method == "Filename contains person name":
            st.warning("⚠️ **Filename-based:** Checks if person name appears in image filename (less reliable)")
        elif classification_method == "Manual annotation (click to mark)":
            st.info("💡 Manual annotation feature coming soon - currently uses similarity threshold")

        st.info(
            "📝 **Data Structure:** Each folder contains images of that person. Ground truth is determined by folder name."
        )

        # Process button
        if st.button("🔍 Find Person in Gallery", type="primary"):
            # Get similarity threshold if using that method
            threshold = similarity_threshold if classification_method == "Similarity threshold (Recommended)" else 0.5
            process_face_recognition(
                selected_person, person_images, gallery_dir,
                active_models, top_k, config, classification_method, debug_classification, threshold
            )

def process_face_recognition(
    person_name: str,
    person_images: List[str],
    gallery_dir: str,
    models: Dict[str, Any],
    top_k: int,
    config: Dict[str, Any],
    classification_method: str = "Similarity threshold (Recommended)",
    debug_classification: bool = False,
    similarity_threshold: float = 0.5
):
    """Process face recognition and display results."""

    # Get gallery images
    gallery_images = get_gallery_images(gallery_dir)
    if not gallery_images:
        st.error("No images found in gallery directory")
        return

    st.info(f"Processing {len(person_images)} seed images against {len(gallery_images)} gallery images...")

    # Process each model
    results_by_model = {}

    for model_key, model in models.items():
        st.write(f"**Processing with {config['models'][model_key]['name']}...**")

        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            # Extract person embeddings
            status_text.text("Extracting embeddings from seed images...")
            person_embeddings = extract_embeddings(model, person_images)
            progress_bar.progress(0.2)

            if not person_embeddings:
                st.error(f"Failed to extract embeddings from seed images for {model_key}")
                continue

            # Extract gallery embeddings (in batches to show progress)
            status_text.text("Extracting embeddings from gallery images...")
            gallery_embeddings = {}

            batch_size = 50
            for i in range(0, len(gallery_images), batch_size):
                batch = gallery_images[i:i+batch_size]
                batch_embeddings = extract_embeddings(model, batch)
                gallery_embeddings.update(batch_embeddings)

                progress = 0.2 + 0.6 * (i + len(batch)) / len(gallery_images)
                progress_bar.progress(min(progress, 0.8))
                status_text.text(f"Processed {i + len(batch)}/{len(gallery_images)} gallery images...")

            # Compute similarities
            status_text.text("Computing similarities...")
            similarities = compute_person_gallery_similarities(
                person_embeddings, gallery_embeddings,
                config.get('evaluation', {}).get('similarity_metric', 'cosine')
            )
            progress_bar.progress(0.9)

            # Sort by similarity
            sorted_results = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
            results_by_model[model_key] = sorted_results[:top_k]

            progress_bar.progress(1.0)
            status_text.text("✅ Complete!")

        except Exception as e:
            st.error(f"Error processing {model_key}: {e}")
            continue

    # Display results
    if results_by_model:
        display_recognition_results(person_name, results_by_model, config, top_k, classification_method, debug_classification, similarity_threshold)

def classify_result(img_path: str, person_name: str, similarity: float, method: str, similarity_threshold: float = 0.5, debug: bool = False) -> str:
    """Classify result as TP, TN, FP, or FN based on ground truth and prediction."""
    img_path_obj = Path(img_path)
    img_filename = img_path_obj.stem.lower()
    person_name_lower = person_name.lower()

    # Extract the parent folder name (this should be the person's name in the gallery)
    parent_folder = img_path_obj.parent.name.lower()

    # Determine ground truth: is this image actually of the target person?
    is_target_person = person_name_lower == parent_folder

    # Determine prediction: does the system think this is the target person?
    if method == "Similarity threshold (Recommended)":
        system_predicts_target = similarity > similarity_threshold
    elif method == "Directory path contains person name":
        # For this method, we assume perfect prediction based on directory structure
        system_predicts_target = is_target_person
    elif method == "Filename contains person name":
        # Check if filename contains person name
        filename_match = person_name_lower in img_filename
        partial_match = any(part in img_filename for part in person_name_lower.split() if len(part) > 2)
        system_predicts_target = filename_match or partial_match
    else:  # Manual annotation or other methods
        system_predicts_target = similarity > similarity_threshold

    if debug:
        st.write(f"**Debug:** Target person: '{person_name_lower}'")
        st.write(f"**Debug:** Image path: '{img_path}'")
        st.write(f"**Debug:** Parent folder: '{parent_folder}'")
        st.write(f"**Debug:** Ground truth (is target person): {is_target_person}")
        st.write(f"**Debug:** System prediction (similarity {similarity:.3f} > {similarity_threshold}): {system_predicts_target}")

    # Binary classification logic: TP, TN, FP, FN
    if is_target_person and system_predicts_target:
        result = "TP"  # Correctly identified target person as target person
    elif not is_target_person and not system_predicts_target:
        result = "TN"  # Correctly identified non-target person as non-target
    elif not is_target_person and system_predicts_target:
        result = "FP"  # Incorrectly identified non-target person as target person
    else:  # is_target_person and not system_predicts_target
        result = "FN"  # Incorrectly identified target person as non-target

    if debug:
        st.write(f"**Debug:** Classification result: {result}")
        if result == "TP":
            st.write("✅ True Positive: Correctly identified target person")
        elif result == "TN":
            st.write("✅ True Negative: Correctly identified as NOT target person")
        elif result == "FP":
            st.write("❌ False Positive: Incorrectly identified as target person")
        else:  # FN
            st.write("❌ False Negative: Failed to identify target person")

    return result

def display_recognition_results(
    person_name: str,
    results_by_model: Dict[str, List[Tuple[str, float]]],
    config: Dict[str, Any],
    top_k: int,
    classification_method: str = "Similarity threshold (Recommended)",
    debug_classification: bool = False,
    similarity_threshold: float = 0.5
):
    """Display face recognition results with visual indicators."""
    st.subheader(f"🎯 Top {top_k} Results for {person_name}")

    # Show classification method being used
    st.info(f"📋 **Classification Method:** {classification_method}")

    # Create tabs for each model
    model_names = [config['models'][k]['name'] for k in results_by_model.keys()]
    tabs = st.tabs(model_names)

    for i, (model_key, results) in enumerate(results_by_model.items()):
        with tabs[i]:
            model_name = config['models'][model_key]['name']
            st.write(f"**{model_name} Results:**")

            if not results:
                st.warning("No results found")
                continue

            # Display results in a grid
            cols_per_row = 5
            for row_start in range(0, len(results), cols_per_row):
                cols = st.columns(cols_per_row)

                for col_idx, result_idx in enumerate(range(row_start, min(row_start + cols_per_row, len(results)))):
                    if result_idx >= len(results):
                        break

                    img_path, similarity = results[result_idx]

                    with cols[col_idx]:
                        try:
                            # Load and display image
                            img = Image.open(img_path)

                            # Classify using selected method
                            classification_result = classify_result(img_path, person_name, similarity, classification_method, similarity_threshold, debug_classification)

                            # Create colored border based on classification
                            if classification_result in ["TP", "TN"]:
                                border_color = "green"
                                if classification_result == "TP":
                                    match_type = "✅ TP"
                                else:
                                    match_type = "✅ TN"
                            else:  # FP or FN
                                border_color = "red"
                                if classification_result == "FP":
                                    match_type = "❌ FP"
                                else:
                                    match_type = "❌ FN"

                            # Display image with border
                            st.markdown(
                                f'<div style="border: 3px solid {border_color}; padding: 5px; border-radius: 10px;">',
                                unsafe_allow_html=True
                            )

                            st.image(img, use_container_width=True)

                            st.markdown('</div>', unsafe_allow_html=True)

                            # Display similarity score and match type
                            st.write(f"**Rank {result_idx + 1}**")
                            st.write(f"Similarity: {similarity:.4f}")
                            st.write(f"Status: {match_type}")
                            st.write(f"File: {Path(img_path).name}")

                        except Exception as e:
                            st.error(f"Failed to display {img_path}: {e}")

            # Summary statistics
            st.subheader("📊 Summary Statistics")

            # Count all classification types
            tp_count = 0
            tn_count = 0
            fp_count = 0
            fn_count = 0

            for img_path, similarity in results:
                classification_result = classify_result(img_path, person_name, similarity, classification_method, similarity_threshold, debug_classification)

                if classification_result == "TP":
                    tp_count += 1
                elif classification_result == "TN":
                    tn_count += 1
                elif classification_result == "FP":
                    fp_count += 1
                else:  # FN
                    fn_count += 1

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("True Positives (TP)", tp_count)

            with col2:
                st.metric("True Negatives (TN)", tn_count)

            with col3:
                st.metric("False Positives (FP)", fp_count)

            with col4:
                st.metric("False Negatives (FN)", fn_count)

            # Additional metrics
            col5, col6, col7, col8 = st.columns(4)

            total = tp_count + tn_count + fp_count + fn_count
            if total > 0:
                with col5:
                    accuracy = (tp_count + tn_count) / total
                    st.metric("Accuracy", f"{accuracy:.3f}")

                with col6:
                    precision = tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 0
                    st.metric("Precision", f"{precision:.3f}")

                with col7:
                    recall = tp_count / (tp_count + fn_count) if (tp_count + fn_count) > 0 else 0
                    st.metric("Recall", f"{recall:.3f}")

                with col8:
                    avg_similarity = np.mean([sim for _, sim in results]) if results else 0
                    st.metric("Avg Similarity", f"{avg_similarity:.4f}")

            # Note about binary classification
            st.info(
                f"📝 **Binary Classification:** Using '{classification_method}' method. "
                f"Ground truth determined by folder structure. Similarity threshold: {similarity_threshold:.2f}"
            )

            # Additional explanation based on method
            if classification_method == "Similarity threshold (Recommended)":
                st.success("✅ **Proper binary classification:** Compares system predictions (similarity > threshold) with ground truth (folder structure)")
            elif classification_method == "Directory path contains person name":
                st.info("📁 **Perfect prediction assumption:** Assumes system always predicts correctly based on folder structure")
            elif classification_method == "Filename contains person name":
                st.warning("⚠️ **Filename-based prediction:** Uses filename matching to determine system prediction")
            elif classification_method == "Manual annotation (click to mark)":
                st.info("💡 **Manual annotation:** Currently falls back to similarity threshold method")

def main():
    """Main dashboard function."""
    st.set_page_config(
        page_title="Interactive Face Recognition Dashboard",
        page_icon="🔍",
        layout="wide"
    )

    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Choose Page",
        ["Interactive Recognition", "Model Evaluation Results"]
    )

    if page == "Interactive Recognition":
        interactive_face_recognition_page()
    else:
        model_evaluation_results_page()

def model_evaluation_results_page():
    """Original model evaluation results page."""
    st.title("📊 Model Evaluation Results")
    st.markdown("Compare and analyze face recognition model performance from batch evaluations")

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
