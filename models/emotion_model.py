"""
ONNX model wrapper for emotion detection.
Provides a clean interface for loading and running ONNX models.
"""
import onnxruntime as ort
import numpy as np
import os
import logging
from typing import List, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


class GenericONNXModel:
    """
    Generic wrapper for ONNX models used for emotion detection.
    
    This class handles model loading, preprocessing, and prediction.
    Supports both CPU and CUDA execution providers.
    """
    def __init__(self, model_path: str = "models/model.onnx", labels: Optional[List[str]] = None):
        """
        Initialize the ONNX model.
        
        Args:
            model_path: Path to the ONNX model file
            labels: Optional list of class labels. If None, classes will be named Class_0, Class_1, etc.
            
        Raises:
            FileNotFoundError: If model file doesn't exist
            RuntimeError: If model cannot be loaded
        """
        self.model_path = model_path
        self.session: Optional[ort.InferenceSession] = None
        self.input_shape: Optional[Tuple] = None
        self.input_name: Optional[str] = None
        self.labels: Optional[List[str]] = labels
        self._load_model()

    def _load_model(self):
        if not os.path.exists(self.model_path):
            logger.error(f"Model file not found at {self.model_path}")
            raise FileNotFoundError(f"Model file not found at {self.model_path}")

        try:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.session = ort.InferenceSession(self.model_path, providers=providers)

            input_info = self.session.get_inputs()[0]
            self.input_name = input_info.name
            self.input_shape = input_info.shape

            logger.info(f"Loaded ONNX model: {self.model_path}")
            logger.info(f"Input name: {self.input_name}")
            logger.info(f"Input shape: {self.input_shape}")
        except Exception as e:
            logger.error(f"Failed to load ONNX model: {e}", exc_info=True)
            raise

    def predict(self, image: np.ndarray) -> List[Dict[str, any]]:
        """
        Run prediction on a preprocessed image.
        
        Args:
            image: Preprocessed image array in CHW format (channels, height, width)
                   or NCHW format (batch, channels, height, width)
                   
        Returns:
            List of dictionaries containing:
            - label: Emotion class name
            - confidence: Confidence score (0-1)
            - percentage: Formatted percentage string
            
            Results are sorted by confidence in descending order.
            
        Raises:
            RuntimeError: If model session is not initialized
        """
        if self.session is None:
            raise RuntimeError("ONNX session not initialized")

        # Add batch dimension if missing
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        image = image.astype(np.float32)

        # Run inference
        outputs = self.session.run(None, {self.input_name: image})
        predictions = outputs[0].squeeze()

        # Apply softmax if multiple classes (convert logits to probabilities)
        if len(predictions.shape) > 0 and predictions.shape[0] > 1:
            predictions = self._softmax(predictions)

        # Format results
        results = []
        for i, score in enumerate(predictions):
            label = self.labels[i] if self.labels and i < len(self.labels) else f"Class_{i}"
            results.append({
                "label": label,
                "confidence": float(score),
                "percentage": f"{score * 100:.2f}%"
            })

        # Sort by confidence (highest first)
        results.sort(key=lambda x: x["confidence"], reverse=True)
        return results

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """
        Compute softmax function for numerical stability.
        
        Args:
            x: Input array (logits)
            
        Returns:
            Softmax probabilities
        """
        # Subtract max for numerical stability
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()

    def get_model_info(self) -> Dict[str, any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary containing:
            - input_shape: Model input shape
            - labels: List of class labels
        """
        return {
            "input_shape": self.input_shape,
            "labels": self.labels
        }
