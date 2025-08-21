"""
Main Face Recognition Model Evaluation Script

This script evaluates face recognition models (Buffalo_L, MobileFaceNet, ArcFace ResNet50, etc.)
on the provided dataset and generates comprehensive evaluation reports.
"""

import os
from dotenv import load_dotenv
import sys
import json
import yaml
import time
import glob
import random
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional
import argparse

# Load environment variables from .env if present
load_dotenv()

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from models import (
    BuffaloLModel, BuffaloSModel, BuffaloMModel, W600KMobileFaceNetModel, GlintR100Model
)
from evaluation.metrics import (
    compute_retrieval_metrics,
    compute_similarity_distributions,
    evaluate_child_adult_confusion,
    create_similarity_plots
)
from evaluation.ios_metrics import iOSEvaluationMetrics
from utils.preprocessing import load_and_preprocess_image
from utils.visualization import create_comparison_table
from utils.data_cleaning import DataCleaner
# CoreML conversion is handled by separate script


class FaceRecognitionEvaluator:
    """Main evaluator class for face recognition models."""
    
    def __init__(self, config_path: str = "config/models.yaml"):
        """
        Initialize the evaluator.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.models = {}
        self.results = {}
        
        # Set random seed for reproducibility
        random.seed(self.config['evaluation']['seed'])
        np.random.seed(self.config['evaluation']['seed'])
        
        # Create output directories
        self.output_dir = Path("outputs")
        self.output_dir.mkdir(exist_ok=True)
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def clean_datasets(self, seeds_dir: str, gallery_dir: str, clean_config: str = None) -> Dict[str, str]:
        """
        Clean datasets before evaluation.
        
        Args:
            seeds_dir: Path to seeds directory
            gallery_dir: Path to gallery directory
            clean_config: Path to cleaning configuration file
            
        Returns:
            Dictionary with paths to cleaned datasets
        """
        print("Cleaning datasets...")
        
        # Load cleaning configuration
        config = {}
        if clean_config and os.path.exists(clean_config):
            with open(clean_config, 'r') as f:
                config = yaml.safe_load(f)
        
        cleaner = DataCleaner(config)
        
        # Clean seeds dataset
        seeds_cleaned = seeds_dir + "_cleaned"
        print(f"Cleaning seeds dataset: {seeds_dir} -> {seeds_cleaned}")
        seeds_results = cleaner.clean_dataset(seeds_dir, seeds_cleaned)
        
        # Clean gallery dataset
        gallery_cleaned = gallery_dir + "_cleaned"
        print(f"Cleaning gallery dataset: {gallery_dir} -> {gallery_cleaned}")
        gallery_results = cleaner.clean_dataset(gallery_dir, gallery_cleaned)
        
        print(f"Dataset cleaning completed:")
        print(f"  Seeds: {seeds_results['valid_persons']}/{seeds_results['total_persons']} persons, {seeds_results['valid_images']} images")
        print(f"  Gallery: {gallery_results['valid_persons']}/{gallery_results['total_persons']} persons, {gallery_results['valid_images']} images")
        
        return {
            'seeds': seeds_cleaned,
            'gallery': gallery_cleaned,
            'seeds_results': seeds_results,
            'gallery_results': gallery_results
        }
    
    def check_model_availability(self, model_config: Dict[str, Any]) -> bool:
        """Check if a model is actually available (not falling back)."""
        from insightface.app import FaceAnalysis

        model_name = model_config.get('model_name')
        if not model_name:
            return False

        try:
            # Try to initialize the specific model
            app = FaceAnalysis(name=model_name)
            return True
        except Exception:
            return False

    def initialize_models(self, selected_models: List[str] = None):
        """Initialize face recognition models (only actually available ones)."""
        print("Checking model availability and initializing face recognition models...")

        # Model classes matching config/models.yaml
        model_classes = {
            'buffalo_l': BuffaloLModel,
            'buffalo_s': BuffaloSModel,
            'buffalo_m': BuffaloMModel,
            'w600k_mbf': W600KMobileFaceNetModel,
            'glintr100': GlintR100Model
        }

        # Get models from config (supports both old tier-based and new unified structure)
        all_models = {}
        if 'models' in self.config:
            # New unified structure
            all_models = self.config.get('models', {})
        else:
            # Legacy tier-based structure (backward compatibility)
            all_models.update(self.config.get('tier1_models', {}))
            all_models.update(self.config.get('tier2_models', {}))

        # Filter models if specific models are requested
        if selected_models:
            all_models = {k: v for k, v in all_models.items() if k in selected_models}

        # Check and initialize models
        for model_key, model_config in all_models.items():
            if model_key in model_classes:
                print(f"  Checking: {model_config['name']} ({model_config.get('model_name')})...", end=' ')

                if self.check_model_availability(model_config):
                    try:
                        print("✅ Available - Initializing...")
                        self.models[model_key] = model_classes[model_key](model_config)
                    except Exception as e:
                        print(f"❌ Failed to initialize: {e}")
                else:
                    print("❌ Not available - Skipping")

        print(f"\n✅ Successfully initialized {len(self.models)} actually available models")
        if len(self.models) == 0:
            print("❌ No models available! Check your InsightFace installation.")
        else:
            print("📋 Available models:")
            for model_key, model in self.models.items():
                model_name = model.config.get('model_name', 'unknown')
                print(f"   - {model.name} ({model_key}) using {model_name}")
    
    def load_dataset(self, seeds_dir: str, gallery_dir: str) -> Dict[str, Any]:
        """
        Load and organize dataset.
        
        Args:
            seeds_dir: Directory containing seed images
            gallery_dir: Directory containing gallery images
            
        Returns:
            Dictionary containing organized dataset
        """
        print("Loading dataset...")
        
        def load_images_from_dir(directory: str) -> Dict[str, List[str]]:
            """Load images organized by person ID."""
            images_by_person = {}
            for person_dir in glob.glob(os.path.join(directory, "*")):
                if os.path.isdir(person_dir):
                    person_id = os.path.basename(person_dir)
                    image_paths = []
                    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp']:
                        image_paths.extend(glob.glob(os.path.join(person_dir, ext)))
                    if image_paths:
                        images_by_person[person_id] = sorted(image_paths)
            return images_by_person
        
        seeds_by_person = load_images_from_dir(seeds_dir)
        gallery_by_person = load_images_from_dir(gallery_dir)
        
        print(f"  Seeds: {len(seeds_by_person)} persons, {sum(len(imgs) for imgs in seeds_by_person.values())} images")
        print(f"  Gallery: {len(gallery_by_person)} persons, {sum(len(imgs) for imgs in gallery_by_person.values())} images")
        
        return {
            'seeds': seeds_by_person,
            'gallery': gallery_by_person
        }
    
    def extract_embeddings(self, model_key: str, image_paths: List[str]) -> Dict[str, np.ndarray]:
        """
        Extract embeddings for a list of images using the specified model.
        
        Args:
            model_key: Key of the model to use
            image_paths: List of image paths
            
        Returns:
            Dictionary mapping image paths to embeddings
        """
        model = self.models[model_key]
        embeddings = {}
        failed_images = []
        
        print(f"  Extracting embeddings with {model.name}...")
        
        for i, image_path in enumerate(image_paths):
            try:
                # Load and preprocess image
                image = load_and_preprocess_image(image_path)
                if image is None:
                    failed_images.append(image_path)
                    continue
                
                # Extract embedding
                embedding = model.extract_embedding(image)
                if embedding is not None:
                    embeddings[image_path] = embedding
                else:
                    failed_images.append(image_path)
                    
            except Exception as e:
                print(f"    Failed to process {image_path}: {e}")
                failed_images.append(image_path)
            
            # Progress update
            if (i + 1) % 10 == 0:
                print(f"    Processed {i + 1}/{len(image_paths)} images")
        
        print(f"    Successfully extracted {len(embeddings)} embeddings, {len(failed_images)} failed")
        return embeddings
    
    def evaluate_model(self, model_key: str, dataset: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate a single model on the dataset.
        
        Args:
            model_key: Key of the model to evaluate
            dataset: Dataset dictionary
            
        Returns:
            Dictionary containing evaluation results
        """
        model = self.models[model_key]
        print(f"\nEvaluating {model.name}...")
        
        # Extract embeddings for seeds and gallery
        all_seed_paths = [path for paths in dataset['seeds'].values() for path in paths]
        all_gallery_paths = [path for paths in dataset['gallery'].values() for path in paths]
        
        seed_embeddings = self.extract_embeddings(model_key, all_seed_paths)
        gallery_embeddings = self.extract_embeddings(model_key, all_gallery_paths)
        
        # Organize embeddings by person
        seed_embeddings_by_person = {}
        for person_id, image_paths in dataset['seeds'].items():
            person_embeddings = [seed_embeddings[path] for path in image_paths if path in seed_embeddings]
            if person_embeddings:
                seed_embeddings_by_person[person_id] = person_embeddings
        
        gallery_embeddings_by_person = {}
        for person_id, image_paths in dataset['gallery'].items():
            person_embeddings = [gallery_embeddings[path] for path in image_paths if path in gallery_embeddings]
            if person_embeddings:
                gallery_embeddings_by_person[person_id] = person_embeddings
        
        # Compute retrieval metrics
        print("  Computing retrieval metrics...")
        # Use per-person centroid as query embedding
        seed_centroids = {
            person_id: np.mean(np.stack(embs, axis=0), axis=0)
            for person_id, embs in seed_embeddings_by_person.items()
            if len(embs) > 0
        }
        gallery_labels = [person_id for person_id, embs in gallery_embeddings_by_person.items() for _ in embs]
        retrieval_metrics = compute_retrieval_metrics(
            seed_centroids,
            gallery_embeddings_by_person,
            list(seed_centroids.keys()),
            gallery_labels,
            top_k_values=self.config['evaluation']['top_k_values'],
            similarity_metric='cosine'
        )
        
        # Compute similarity distributions
        print("  Computing similarity distributions...")
        same_person_scores = []
        different_person_scores = []
        
        # Generate same-person and different-person pairs
        for person_id, seed_embs in seed_embeddings_by_person.items():
            if person_id in gallery_embeddings_by_person:
                gallery_embs = gallery_embeddings_by_person[person_id]
                
                # Same person similarities
                for seed_emb in seed_embs:
                    for gallery_emb in gallery_embs:
                        similarity = np.dot(seed_emb, gallery_emb) / (np.linalg.norm(seed_emb) * np.linalg.norm(gallery_emb))
                        same_person_scores.append(similarity)
                
                # Different person similarities (sample to avoid too many pairs)
                other_persons = [pid for pid in gallery_embeddings_by_person.keys() if pid != person_id]
                if other_persons:
                    sample_size = min(len(same_person_scores), len(other_persons) * 10)
                    for _ in range(sample_size):
                        other_person = random.choice(other_persons)
                        other_emb = random.choice(gallery_embeddings_by_person[other_person])
                        seed_emb = random.choice(seed_embs)
                        similarity = np.dot(seed_emb, other_emb) / (np.linalg.norm(seed_emb) * np.linalg.norm(other_emb))
                        different_person_scores.append(similarity)
        
        similarity_analysis = compute_similarity_distributions(
            same_person_scores,
            different_person_scores,
            fpr_targets=self.config['evaluation']['fpr_targets']
        )
        
        # Get performance statistics
        performance_stats = model.get_performance_stats()
        
        # Create results dictionary
        results = {
            'model_name': model.name,
            'model_key': model_key,
            'retrieval_metrics': retrieval_metrics,
            'similarity_analysis': similarity_analysis,
            'performance_stats': performance_stats,
            'model_info': model.get_model_info(),
            'dataset_stats': {
                'num_seed_persons': len(seed_embeddings_by_person),
                'num_gallery_persons': len(gallery_embeddings_by_person),
                'num_seed_embeddings': sum(len(embs) for embs in seed_embeddings_by_person.values()),
                'num_gallery_embeddings': sum(len(embs) for embs in gallery_embeddings_by_person.values())
            }
        }
        
        return results
    
    def save_results(self, model_key: str, results: Dict[str, Any]):
        """Save evaluation results to files."""
        model_output_dir = self.output_dir / "evaluations" / model_key
        model_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save summary JSON
        summary_path = model_output_dir / "summary.json"
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save detailed CSV results
        csv_data = [{
            'model': results['model_name'],
            'precision_at_10': results['retrieval_metrics'].get('precision_at_10', 0),
            'precision_at_50': results['retrieval_metrics'].get('precision_at_50', 0),
            'precision_at_100': results['retrieval_metrics'].get('precision_at_100', 0),
            'mAP': results['retrieval_metrics'].get('mAP', 0),
            'avg_latency_ms': results['performance_stats'].get('avg_latency_ms', 0),
            'avg_inference_memory_mb': results['performance_stats'].get('avg_inference_memory_mb', 0)
        }]
        
        csv_path = model_output_dir / "results.csv"
        pd.DataFrame(csv_data).to_csv(csv_path, index=False)
        
        # Create similarity plots
        plots_dir = model_output_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        same_person_scores = results['similarity_analysis']['distributions']['same_person_scores']
        different_person_scores = results['similarity_analysis']['distributions']['different_person_scores']
        
        create_similarity_plots(
            same_person_scores,
            different_person_scores,
            results['model_name'],
            str(plots_dir)
        )
        
        print(f"  Results saved to {model_output_dir}")
    
    def run_evaluation(self, seeds_dir: str, gallery_dir: str, clean_data: bool = False, clean_config: str = None, selected_models: List[str] = None):
        """Run complete evaluation pipeline."""
        print("Starting Face Recognition Model Evaluation")
        print("=" * 50)

        # Clean datasets if requested
        if clean_data:
            cleaned_paths = self.clean_datasets(seeds_dir, gallery_dir, clean_config)
            seeds_dir = cleaned_paths['seeds']
            gallery_dir = cleaned_paths['gallery']

        # Initialize models
        self.initialize_models(selected_models)
        
        # Load dataset
        dataset = self.load_dataset(seeds_dir, gallery_dir)
        
        # Evaluate each model
        for model_key in self.models.keys():
            try:
                results = self.evaluate_model(model_key, dataset)
                self.results[model_key] = results
                self.save_results(model_key, results)
                
                # Reset model stats for next evaluation
                self.models[model_key].reset_stats()
                
            except Exception as e:
                print(f"Failed to evaluate {model_key}: {e}")
                continue
        
        # Create comparison table
        self.create_comparison_report()
        
        print("\nEvaluation completed!")
    
    def create_comparison_report(self):
        """Create a comparison report across all models."""
        print("\nCreating comparison report...")
        
        comparison_data = []
        for model_key, results in self.results.items():
            comparison_data.append({
                'Model': results['model_name'],
                'mAP': results['retrieval_metrics'].get('mAP', 0),
                'Precision@10': results['retrieval_metrics'].get('precision_at_10', 0),
                'Precision@50': results['retrieval_metrics'].get('precision_at_50', 0),
                'Precision@100': results['retrieval_metrics'].get('precision_at_100', 0),
                'Avg Latency (ms)': results['performance_stats'].get('avg_latency_ms', 0),
                'Max Latency (ms)': results['performance_stats'].get('max_latency_ms', 0),
                'Avg Inference Memory (MB)': results['performance_stats'].get('avg_inference_memory_mb', 0),
                'Peak Inference Memory (MB)': results['performance_stats'].get('peak_inference_memory_mb', 0),
                'Min Inference Memory (MB)': results['performance_stats'].get('min_inference_memory_mb', 0),
                'Best F1': results['similarity_analysis']['thresholds']['best_f1']['f1'],
                'Best Threshold': results['similarity_analysis']['thresholds']['best_f1']['threshold'],
                'TPR@FPR=1e-3': (
                    results['similarity_analysis']['thresholds'].get('fpr_0.001') or
                    results['similarity_analysis']['thresholds'].get('fpr_0.0010') or
                    results['similarity_analysis']['thresholds'].get('fpr_0.0010000000000000009') or
                    results['similarity_analysis']['thresholds'].get('fpr_0.0010000000000000002') or
                    results['similarity_analysis']['thresholds'].get('fpr_0.001000000000000') or
                    results['similarity_analysis']['thresholds'].get('fpr_0.0010')
                )['tpr'] if any(k.startswith('fpr_') for k in results['similarity_analysis']['thresholds'].keys()) else 0.0,
                'EER': results['similarity_analysis']['thresholds']['eer']['eer']
            })
        
        # Save comparison table
        comparison_df = pd.DataFrame(comparison_data)
        reports_dir = self.output_dir / "reports"
        reports_dir.mkdir(exist_ok=True)
        comparison_path = reports_dir / "model_comparison.csv"
        comparison_df.to_csv(comparison_path, index=False)
        
        # Print comparison table
        print("\nModel Comparison:")
        print(comparison_df.to_string(index=False, float_format='%.4f'))
        
        # Save summary
        summary_path = reports_dir / "evaluation_summary.json"
        with open(summary_path, 'w') as f:
            json.dump({
                'evaluation_date': time.strftime('%Y-%m-%d %H:%M:%S'),
                'models_evaluated': list(self.results.keys()),
                'comparison_data': comparison_data
            }, f, indent=2)
        
        print(f"\nComparison report saved to {self.output_dir}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Face Recognition Model Evaluation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic evaluation
  python main.py --seeds data/seeds --gallery data/gallery
  
  # Evaluation with data cleaning
  python main.py --seeds data/seeds --gallery data/gallery --clean-data
  
  # Evaluation with custom cleaning config
  python main.py --seeds data/seeds --gallery data/gallery --clean-data --clean-config config/custom_cleaning.yaml
  
  # Clean data only (without evaluation)
  python clean_dataset.py --input data/gallery --output data/gallery_cleaned
        """
    )
    
    parser.add_argument('--seeds', default='data/seeds', help='Path to seeds directory')
    parser.add_argument('--gallery', default='data/gallery', help='Path to gallery directory')
    parser.add_argument('--config', default='config/models.yaml', help='Path to config file')
    parser.add_argument('--clean-data', action='store_true', help='Clean datasets before evaluation')
    parser.add_argument('--clean-config', help='Path to cleaning configuration file')
    
    args = parser.parse_args()
    
    # Validate paths
    if not os.path.exists(args.seeds):
        print(f"Error: Seeds directory not found: {args.seeds}")
        return
    
    if not os.path.exists(args.gallery):
        print(f"Error: Gallery directory not found: {args.gallery}")
        return
    
    if not os.path.exists(args.config):
        print(f"Error: Config file not found: {args.config}")
        return
    
    # Run evaluation
    evaluator = FaceRecognitionEvaluator(args.config)
    evaluator.run_evaluation(args.seeds, args.gallery, args.clean_data, args.clean_config)


if __name__ == "__main__":
    main()
