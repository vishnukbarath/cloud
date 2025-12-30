"""
Configuration management for the emotion detection application.
Uses environment variables with sensible defaults.
"""
import os
from typing import List
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    """Application configuration"""
    
    # Server configuration
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", 8000))
    RELOAD: bool = os.getenv("RELOAD", "true").lower() == "true"
    
    # Model configuration
    MODEL_PATH: str = os.getenv("MODEL_PATH", "models/mood_model.onnx")
    MODEL_LABELS: List[str] = os.getenv(
        "MODEL_LABELS", 
        "angry,disgust,fearful,happy,neutral,sad,surprised"
    ).split(",")
    
    # Security configuration
    ALLOWED_ORIGINS: List[str] = os.getenv("ALLOWED_ORIGINS", "*").split(",")
    TRUSTED_HOSTS: List[str] = os.getenv("TRUSTED_HOSTS", "*").split(",")
    MAX_FILE_SIZE: int = int(os.getenv("MAX_FILE_SIZE", str(10 * 1024 * 1024)))  # 10MB
    
    # Logging configuration
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", "app.log")
    
    # Feature flags
    AUTO_OPEN_BROWSER: bool = os.getenv("AUTO_OPEN_BROWSER", "true").lower() == "true"
    
    @classmethod
    def get_model_labels(cls) -> List[str]:
        """Get model labels as a list"""
        return [label.strip() for label in cls.MODEL_LABELS if label.strip()]

