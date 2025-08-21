"""
Data Cleaning Utilities

This module provides utilities for cleaning and filtering face recognition datasets
to remove noise like non-human images, multi-person images, and incorrect person images.
"""

import cv2
import numpy as np
import os
import glob
from typing import List, Dict, Tuple, Optional, Set
from pathlib import Path
import json
from insightface.app import FaceAnalysis
from deepface import DeepFace
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCleaner:
    """Data cleaner for face recognition datasets."""
    
    def __init__(self, config: Dict = None):
        """
        Initialize the data cleaner.
        
        Args:
            config: Configuration dictionary for cleaning parameters
        """
        self.config = config or {
            'min_face_size': 80,  # Minimum face size in pixels
            'max_faces_per_image': 1,  # Maximum number of faces allowed per image
            'confidence_threshold': 0.7,  # Minimum confidence for face detection
            'min_image_size': [100, 100],  # Minimum image dimensions
            'max_image_size': [2000, 2000],  # Maximum image dimensions
            'supported_formats': ['.jpg', '.jpeg', '.png', '.bmp', '.webp'],
            'save_cleaning_report': True,
            'backup_original': True
        }
        
        # Initialize face detection
        try:
            self.face_app = FaceAnalysis(name="buffalo_l")
            ctx_id = 0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else -1
            self.face_app.prepare(ctx_id=ctx_id, det_size=(640, 640))
            logger.info("Face detection initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize face detection: {e}")
            self.face_app = None
    
    def check_image_quality(self, image_path: str) -> Dict[str, any]:
        """
        Check image quality and basic properties.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary with quality metrics and issues
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return {
                    'valid': False,
                    'issues': ['Failed to load image'],
                    'size': None,
                    'aspect_ratio': None
                }
            
            height, width = image.shape[:2]
            
            # Check image size
            min_h, min_w = self.config['min_image_size']
            max_h, max_w = self.config['max_image_size']
            
            issues = []
            if height < min_h or width < min_w:
                issues.append(f'Image too small: {width}x{height}')
            if height > max_h or width > max_w:
                issues.append(f'Image too large: {width}x{height}')
            
            # Check aspect ratio
            aspect_ratio = width / height
            if aspect_ratio < 0.5 or aspect_ratio > 2.0:
                issues.append(f'Extreme aspect ratio: {aspect_ratio:.2f}')
            
            return {
                'valid': len(issues) == 0,
                'issues': issues,
                'size': (width, height),
                'aspect_ratio': aspect_ratio
            }
            
        except Exception as e:
            return {
                'valid': False,
                'issues': [f'Error processing image: {str(e)}'],
                'size': None,
                'aspect_ratio': None
            }
    
    def detect_faces(self, image_path: str) -> Dict[str, any]:
        """
        Detect faces in an image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary with face detection results
        """
        if self.face_app is None:
            return {
                'valid': False,
                'issues': ['Face detection not available'],
                'num_faces': 0,
                'faces': []
            }
        
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return {
                    'valid': False,
                    'issues': ['Failed to load image'],
                    'num_faces': 0,
                    'faces': []
                }
            
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            faces = self.face_app.get(image_rgb)
            
            # Filter faces by confidence
            valid_faces = []
            for face in faces:
                if hasattr(face, 'det_score') and face.det_score >= self.config['confidence_threshold']:
                    # Check face size
                    bbox = face.bbox
                    face_width = bbox[2] - bbox[0]
                    face_height = bbox[3] - bbox[1]
                    
                    if face_width >= self.config['min_face_size'] and face_height >= self.config['min_face_size']:
                        valid_faces.append({
                            'bbox': bbox,
                            'confidence': face.det_score,
                            'size': (face_width, face_height)
                        })
            
            issues = []
            if len(valid_faces) == 0:
                issues.append('No valid faces detected')
            elif len(valid_faces) > self.config['max_faces_per_image']:
                issues.append(f'Too many faces: {len(valid_faces)}')
            
            return {
                'valid': len(issues) == 0,
                'issues': issues,
                'num_faces': len(valid_faces),
                'faces': valid_faces
            }
            
        except Exception as e:
            return {
                'valid': False,
                'issues': [f'Face detection error: {str(e)}'],
                'num_faces': 0,
                'faces': []
            }
    
    def validate_person_consistency(self, person_dir: str, reference_embeddings: List[np.ndarray] = None) -> Dict[str, any]:
        """
        Validate that all images in a person directory contain the same person.
        
        Args:
            person_dir: Directory containing images of one person
            reference_embeddings: Optional reference embeddings for comparison
            
        Returns:
            Dictionary with validation results
        """
        if self.face_app is None:
            return {
                'valid': False,
                'issues': ['Face detection not available'],
                'consistent_images': [],
                'inconsistent_images': []
            }
        
        try:
            # Get all image files
            image_files = []
            for ext in self.config['supported_formats']:
                image_files.extend(glob.glob(os.path.join(person_dir, f"*{ext}")))
                image_files.extend(glob.glob(os.path.join(person_dir, f"*{ext.upper()}")))
            
            if len(image_files) == 0:
                return {
                    'valid': False,
                    'issues': ['No images found'],
                    'consistent_images': [],
                    'inconsistent_images': []
                }
            
            # Extract embeddings for all images
            print("="*50)
            print(f"Extracting embeddings for {len(image_files)} images")
            embeddings = {}
            for count, image_path in enumerate(image_files):
                try:
                    image = cv2.imread(image_path)
                    if image is None:
                        continue
                    
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    faces = self.face_app.get(image_rgb)
                    
                    if faces and len(faces) > 0:
                        # Get the largest face
                        faces.sort(key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
                        embedding = faces[0].embedding
                        embeddings[image_path] = embedding
                    
                    print(f"{count}: Extracted embedding for {image_path}")
                        
                except Exception as e:
                    logger.warning(f"Failed to extract embedding from {image_path}: {e}")
                    continue
            
            print("\n")
            print(f"Extracted embeddings for {len(embeddings)} images")
            print("="*50)
            
            if len(embeddings) < 2:
                return {
                    'valid': False,
                    'issues': ['Insufficient valid images for consistency check'],
                    'consistent_images': list(embeddings.keys()),
                    'inconsistent_images': []
                }
            
            # Check consistency
            embedding_list = list(embeddings.values())
            consistent_images = []
            inconsistent_images = []
            
            # Use first embedding as reference
            reference_emb = embedding_list[0]
            reference_path = list(embeddings.keys())[0]
            consistent_images.append(reference_path)
            
            for i, (image_path, embedding) in enumerate(embeddings.items()):
                if i == 0:  # Skip reference image
                    continue
                
                # Compute similarity
                similarity = np.dot(reference_emb, embedding) / (np.linalg.norm(reference_emb) * np.linalg.norm(embedding))
                
                # Threshold for same person (adjust as needed)
                if similarity >= 0.6:  # Conservative threshold
                    consistent_images.append(image_path)
                else:
                    inconsistent_images.append(image_path)
            
            issues = []
            if len(inconsistent_images) > 0:
                issues.append(f'{len(inconsistent_images)} inconsistent images found')
            
            if len(consistent_images) < 2:
                issues.append('Too few consistent images')
            
            return {
                'valid': len(issues) == 0,
                'issues': issues,
                'consistent_images': consistent_images,
                'inconsistent_images': inconsistent_images,
                'num_consistent': len(consistent_images),
                'num_inconsistent': len(inconsistent_images)
            }
            
        except Exception as e:
            return {
                'valid': False,
                'issues': [f'Consistency check error: {str(e)}'],
                'consistent_images': [],
                'inconsistent_images': []
            }
    
    def clean_dataset(self, dataset_dir: str, output_dir: str = None) -> Dict[str, any]:
        """
        Clean an entire dataset directory.
        
        Args:
            dataset_dir: Root directory of the dataset
            output_dir: Output directory for cleaned dataset (optional)
            
        Returns:
            Dictionary with cleaning results
        """
        if output_dir is None:
            output_dir = dataset_dir + "_cleaned"
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        cleaning_results = {
            'total_persons': 0,
            'valid_persons': 0,
            'removed_persons': 0,
            'total_images': 0,
            'valid_images': 0,
            'removed_images': 0,
            'person_results': {},
            'issues_summary': {}
        }
        
        # Process each person directory
        for person_dir in glob.glob(os.path.join(dataset_dir, "*")):
            if not os.path.isdir(person_dir):
                continue
            
            person_name = os.path.basename(person_dir)
            cleaning_results['total_persons'] += 1
            
            logger.info(f"Processing person: {person_name}")
            
            # Check person consistency
            consistency_result = self.validate_person_consistency(person_dir)
            
            if not consistency_result['valid']:
                cleaning_results['removed_persons'] += 1
                cleaning_results['person_results'][person_name] = {
                    'status': 'removed',
                    'issues': consistency_result['issues'],
                    'num_images': len(consistency_result['consistent_images']) + len(consistency_result['inconsistent_images'])
                }
                continue
            
            # Create person directory in output
            person_output_dir = os.path.join(output_dir, person_name)
            os.makedirs(person_output_dir, exist_ok=True)
            
            # Copy valid images
            valid_images = consistency_result['consistent_images']
            for image_path in valid_images:
                try:
                    # Check individual image quality
                    quality_result = self.check_image_quality(image_path)
                    face_result = self.detect_faces(image_path)
                    
                    if quality_result['valid'] and face_result['valid']:
                        # Copy image
                        image_name = os.path.basename(image_path)
                        output_path = os.path.join(person_output_dir, image_name)
                        
                        if self.config['backup_original']:
                            import shutil
                            shutil.copy2(image_path, output_path)
                        else:
                            import shutil
                            shutil.move(image_path, output_path)
                        
                        cleaning_results['valid_images'] += 1
                    else:
                        cleaning_results['removed_images'] += 1
                        
                except Exception as e:
                    logger.warning(f"Failed to process {image_path}: {e}")
                    cleaning_results['removed_images'] += 1
            
            cleaning_results['total_images'] += len(valid_images)
            cleaning_results['valid_persons'] += 1
            
            cleaning_results['person_results'][person_name] = {
                'status': 'valid',
                'num_images': len(valid_images),
                'issues': consistency_result['issues']
            }
        
        # Save cleaning report
        if self.config['save_cleaning_report']:
            report_path = os.path.join(output_dir, "cleaning_report.json")
            with open(report_path, 'w') as f:
                json.dump(cleaning_results, f, indent=2)
        
        logger.info(f"Dataset cleaning completed:")
        logger.info(f"  Total persons: {cleaning_results['total_persons']}")
        logger.info(f"  Valid persons: {cleaning_results['valid_persons']}")
        logger.info(f"  Removed persons: {cleaning_results['removed_persons']}")
        logger.info(f"  Total images: {cleaning_results['total_images']}")
        logger.info(f"  Valid images: {cleaning_results['valid_images']}")
        logger.info(f"  Removed images: {cleaning_results['removed_images']}")
        
        return cleaning_results
    
    def create_cleaning_config(self, output_path: str = "config/cleaning_config.yaml"):
        """
        Create a template cleaning configuration file.
        
        Args:
            output_path: Path to save the configuration file
        """
        config_template = {
            'min_face_size': 80,
            'max_faces_per_image': 1,
            'confidence_threshold': 0.7,
            'min_image_size': [100, 100],
            'max_image_size': [2000, 2000],
            'supported_formats': ['.jpg', '.jpeg', '.png', '.bmp', '.webp'],
            'save_cleaning_report': True,
            'backup_original': True,
            'person_consistency_threshold': 0.6,
            'max_inconsistent_ratio': 0.3  # Maximum ratio of inconsistent images allowed
        }
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        import yaml
        with open(output_path, 'w') as f:
            yaml.dump(config_template, f, default_flow_style=False, indent=2)
        
        logger.info(f"Cleaning configuration template saved to {output_path}")


def clean_dataset_cli():
    """Command-line interface for dataset cleaning."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Clean face recognition dataset')
    parser.add_argument('--input', required=True, help='Input dataset directory')
    parser.add_argument('--output', help='Output directory for cleaned dataset')
    parser.add_argument('--config', default='config/cleaning_config.yaml', help='Cleaning configuration file')
    parser.add_argument('--create-config', action='store_true', help='Create configuration template')
    
    args = parser.parse_args()
    
    if args.create_config:
        cleaner = DataCleaner()
        cleaner.create_cleaning_config(args.config)
        return
    
    # Load configuration
    config = {}
    if os.path.exists(args.config):
        import yaml
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    
    # Initialize cleaner
    cleaner = DataCleaner(config)
    
    # Clean dataset
    output_dir = args.output or (args.input + "_cleaned")
    results = cleaner.clean_dataset(args.input, output_dir)
    
    print(f"\nCleaning completed!")
    print(f"Output directory: {output_dir}")
    print(f"Valid persons: {results['valid_persons']}/{results['total_persons']}")
    print(f"Valid images: {results['valid_images']}/{results['total_images']}")


if __name__ == "__main__":
    clean_dataset_cli()
