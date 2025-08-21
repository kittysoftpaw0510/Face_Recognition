"""
Image Preprocessing Utilities

This module provides utilities for loading and preprocessing images
for face recognition models.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List
from insightface.app import FaceAnalysis


def load_and_preprocess_image(image_path: str) -> Optional[np.ndarray]:
    """
    Load and preprocess an image for face recognition.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Preprocessed image tensor or None if processing fails
    """
    try:
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Failed to load image: {image_path}")
            return None
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        return image_rgb
        
    except Exception as e:
        print(f"Error preprocessing image {image_path}: {e}")
        return None


def detect_and_align_face(
    image: np.ndarray,
    face_app: FaceAnalysis,
    output_size: Tuple[int, int] = (112, 112)
) -> Optional[np.ndarray]:
    """
    Detect and align a face in an image using 5-point alignment.
    
    Args:
        image: Input image in RGB format
        face_app: InsightFace FaceAnalysis app
        output_size: Output size for aligned face
        
    Returns:
        Aligned face image or None if detection/alignment fails
    """
    try:
        # Detect faces
        # Ensure uint8 RGB
        img = image
        if img.dtype != np.uint8:
            imgf = img.astype(np.float32)
            vmin, vmax = float(np.min(imgf)), float(np.max(imgf))
            if vmax <= 1.5 and vmin >= 0.0:
                imgf = imgf * 255.0
            elif vmin < 0.0 and vmax <= 1.5:
                imgf = imgf * 128.0 + 127.5
            img = np.clip(imgf, 0, 255).astype(np.uint8)

        faces = face_app.get(img)
        if not faces:
            return None
        
        # Sort faces by size (largest first)
        faces.sort(key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
        
        for face in faces:
            # Check if face has keypoints
            if not hasattr(face, 'kps') or face.kps is None or face.kps.shape != (5, 2):
                continue
            
            # 5-point alignment
            src_points = np.array(face.kps, dtype=np.float32)
            
            # Standard 5-point alignment template
            dst_points = np.array([
                [38.2946, 51.6963],  # Left eye
                [73.5318, 51.5014],  # Right eye
                [56.0252, 71.7366],  # Nose
                [41.5493, 92.3655],  # Left mouth corner
                [70.7299, 92.2041]   # Right mouth corner
            ], dtype=np.float32)
            
            # Compute transformation matrix
            transform_matrix = cv2.estimateAffinePartial2D(src_points, dst_points, method=cv2.LMEDS)[0]
            if transform_matrix is None:
                continue
            
            # Apply transformation
            aligned_face = cv2.warpAffine(image, transform_matrix, output_size, borderValue=0)
            
            return aligned_face
        
        return None
        
    except Exception as e:
        print(f"Error in face detection/alignment: {e}")
        return None


def normalize_image(
    image: np.ndarray,
    mean: List[float] = [127.5, 127.5, 127.5],
    std: List[float] = [128.0, 128.0, 128.0],
    normalization_type: str = "minmax"
) -> np.ndarray:
    """
    Normalize image for model input.
    
    Args:
        image: Input image (H, W, 3) in RGB format
        mean: Mean values for normalization
        std: Standard deviation values for normalization
        normalization_type: Type of normalization ("minmax" or "zscore")
        
    Returns:
        Normalized image
    """
    image = image.astype(np.float32)
    
    if normalization_type == "minmax":
        # Normalize to [-1, 1] range
        image = (image - np.array(mean)) / np.array(std)
    elif normalization_type == "zscore":
        # Z-score normalization
        image = (image - np.array(mean)) / np.array(std)
    else:
        raise ValueError(f"Unknown normalization type: {normalization_type}")
    
    return image


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int],
    interpolation: int = cv2.INTER_LINEAR
) -> np.ndarray:
    """
    Resize image to target size.
    
    Args:
        image: Input image
        target_size: Target size (width, height)
        interpolation: Interpolation method
        
    Returns:
        Resized image
    """
    return cv2.resize(image, target_size, interpolation=interpolation)


def convert_to_tensor_format(image: np.ndarray, format_type: str = "NCHW") -> np.ndarray:
    """
    Convert image to tensor format.
    
    Args:
        image: Input image (H, W, 3)
        format_type: Target format ("NCHW" or "NHWC")
        
    Returns:
        Image in tensor format
    """
    if format_type == "NCHW":
        # Convert HWC to CHW
        return np.transpose(image, (2, 0, 1))
    elif format_type == "NHWC":
        # Already in HWC format
        return image
    else:
        raise ValueError(f"Unknown format type: {format_type}")


def preprocess_for_model(
    image: np.ndarray,
    model_config: dict,
    face_app: Optional[FaceAnalysis] = None
) -> Optional[np.ndarray]:
    """
    Complete preprocessing pipeline for a specific model.
    
    Args:
        image: Input image in RGB format
        model_config: Model configuration dictionary
        face_app: FaceAnalysis app for detection/alignment
        
    Returns:
        Preprocessed image tensor ready for model input
    """
    try:
        # Face detection and alignment if face_app is provided
        if face_app is not None:
            aligned_face = detect_and_align_face(
                image, 
                face_app, 
                tuple(model_config['input_size'])
            )
            if aligned_face is None:
                return None
            image = aligned_face
        
        # Resize if needed
        if image.shape[:2] != tuple(model_config['input_size']):
            image = resize_image(image, tuple(model_config['input_size']))
        
        # Normalize
        preprocessing = model_config['preprocessing']
        image = normalize_image(
            image,
            preprocessing['mean'],
            preprocessing['std'],
            preprocessing.get('normalization', 'minmax')
        )
        
        # Convert to tensor format
        image = convert_to_tensor_format(image, "NCHW")
        
        return image
        
    except Exception as e:
        print(f"Error in preprocessing pipeline: {e}")
        return None
