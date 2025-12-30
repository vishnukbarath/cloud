"""
Image preprocessing utilities for emotion detection model.
Handles image resizing, normalization, and format conversion.
"""
from PIL import Image
from typing import Tuple
import numpy as np


def preprocess_image(image: Image.Image, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Preprocess an image for model inference.
    
    Args:
        image: PIL Image object to preprocess
        target_size: Target size as (width, height) tuple
        
    Returns:
        Preprocessed image as numpy array in CHW format (channels, height, width)
        with values normalized to [0, 1] range
        
    Raises:
        ValueError: If image cannot be processed
    """
    try:
        # Resize image to target size using high-quality resampling
        image = image.resize(target_size, Image.Resampling.LANCZOS)
        
        # Convert to numpy array and normalize to [0, 1]
        array = np.array(image).astype(np.float32) / 255.0

        # Handle grayscale images
        if array.ndim == 2:
            array = np.expand_dims(array, axis=-1)

        # Convert single channel to RGB (repeat channel 3 times)
        if array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=-1)

        # Convert from HWC (Height, Width, Channels) to CHW (Channels, Height, Width)
        # This is the format expected by most PyTorch/ONNX models
        array = np.transpose(array, (2, 0, 1))
        
        return array
    except Exception as e:
        raise ValueError(f"Failed to preprocess image: {str(e)}") from e
