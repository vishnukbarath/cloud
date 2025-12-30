from fastapi import FastAPI, File, UploadFile, HTTPException, Request, status
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field
from PIL import Image
import base64, io, os
import webbrowser
import threading
import logging
from datetime import datetime

from models.emotion_model import GenericONNXModel
from utils.image_processing import preprocess_image
from config import Config

# Configure logging
logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL.upper(), logging.INFO),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(Config.LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Emotion Detection API",
    version="1.0.0",
    description="Real-time emotion detection using ONNX models",
    docs_url="/docs",
    redoc_url="/redoc"
)


# Request/Response models
class Base64ImageRequest(BaseModel):
    """Request model for base64 image detection"""
    image: str = Field(..., description="Base64-encoded image string")


class ErrorResponse(BaseModel):
    """Standard error response model"""
    success: bool = False
    error: str
    detail: str = None


# Exception handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle request validation errors"""
    logger.warning(f"Validation error: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "success": False,
            "error": "Validation error",
            "detail": exc.errors()
        }
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions with consistent format"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "status_code": exc.status_code
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions"""
    logger.error(f"Unexpected error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error": "Internal server error",
            "detail": "An unexpected error occurred. Please try again later."
        }
    )

# Security: Trusted hosts (optional, configure via env)
if Config.TRUSTED_HOSTS != ["*"]:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=Config.TRUSTED_HOSTS)

# CORS - Configure for production (use environment variables)
allowed_origins = Config.ALLOWED_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    max_age=3600
)

# Static
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load model
try:
    model_labels = Config.get_model_labels()
    model = GenericONNXModel(model_path=Config.MODEL_PATH, labels=model_labels)
    logger.info(f"Model loaded successfully from {Config.MODEL_PATH}")
except Exception as e:
    logger.error(f"Failed to load model: {e}", exc_info=True)
    model = None


@app.get("/")
async def root() -> RedirectResponse:
    """
    Root endpoint that redirects to the main application page.
    
    Returns:
        Redirect response to the static HTML page
    """
    return RedirectResponse(url="/static/index.html")


@app.post("/detect-emotion")
async def detect_emotion(file: UploadFile = File(...)) -> JSONResponse:
    """
    Detect emotions in an uploaded image file.
    
    Args:
        file: Uploaded image file (JPEG, PNG, WebP, or GIF)
        
    Returns:
        JSON response with detected emotions and confidence scores
        
    Raises:
        HTTPException: If model is not loaded, file is invalid, or processing fails
    """
    try:
        if model is None:
            logger.error("Model not loaded when attempting detection")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded. Please check server logs."
            )

        # Validate file type
        allowed_types = ["image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif"]
        if not file.content_type or file.content_type not in allowed_types:
            logger.warning(f"Invalid file type uploaded: {file.content_type}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File must be an image. Allowed types: {', '.join(allowed_types)}"
            )

        logger.info(f"Processing image upload: {file.filename}")
        image_data = await file.read()
        
        if len(image_data) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty file uploaded"
            )
        
        if len(image_data) > Config.MAX_FILE_SIZE:
            logger.warning(f"File too large: {len(image_data)} bytes (max: {Config.MAX_FILE_SIZE})")
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File size exceeds maximum allowed size of {Config.MAX_FILE_SIZE // (1024*1024)}MB"
            )
        
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        input_shape = model.input_shape[-2:]
        input_array = preprocess_image(image, input_shape)
        results = model.predict(input_array)
        
        logger.info(f"Successfully processed image: {file.filename}")
        return JSONResponse(content={"success": True, "results": results})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.post("/detect-emotion-base64", response_model=dict)
async def detect_emotion_base64(data: Base64ImageRequest) -> JSONResponse:
    """
    Detect emotions in a base64-encoded image.
    
    Args:
        data: Dictionary containing 'image' key with base64-encoded image string
        
    Returns:
        JSON response with detected emotions and confidence scores
        
    Raises:
        HTTPException: If model is not loaded, image data is invalid, or processing fails
    """
    try:
        if model is None:
            logger.error("Model not loaded when attempting base64 detection")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded. Please check server logs."
            )

        if not data.image or not data.image.strip():
            logger.warning("Base64 request missing image data")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No image provided"
            )

        logger.info("Processing base64 image")
        try:
            image_str = data.image.split(",")[1] if "," in data.image else data.image
            image_data = base64.b64decode(image_str, validate=True)
        except Exception as e:
            logger.error(f"Failed to decode base64 image: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid base64 image data. Please ensure the image is properly encoded."
            )
        
        if len(image_data) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Empty image data"
            )
        
        if len(image_data) > Config.MAX_FILE_SIZE:
            logger.warning(f"Base64 image too large: {len(image_data)} bytes (max: {Config.MAX_FILE_SIZE})")
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Image size exceeds maximum allowed size of {Config.MAX_FILE_SIZE // (1024*1024)}MB"
            )
        
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        input_shape = model.input_shape[-2:]
        input_array = preprocess_image(image, input_shape)
        results = model.predict(input_array)
        
        logger.info("Successfully processed base64 image")
        return JSONResponse(content={"success": True, "results": results})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing base64 image: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.get("/health")
async def health_check() -> dict:
    """
    Health check endpoint for monitoring and status checks.
    
    Returns:
        Dictionary containing:
        - status: Health status ("healthy")
        - model_loaded: Whether the emotion detection model is loaded
        - timestamp: Current server timestamp
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/model-info")
async def model_info() -> dict:
    """
    Get information about the loaded emotion detection model.
    
    Returns:
        Dictionary containing:
        - model_loaded: Whether the model is loaded
        - input_shape: Model input shape (if loaded)
        - labels: List of emotion labels (if loaded)
    """
    if model is None:
        return {"model_loaded": False}
    info = model.get_model_info()
    return {
        "model_loaded": True,
        "input_shape": info["input_shape"],
        "labels": info["labels"]
    }


def open_browser() -> None:
    """
    Automatically open browser when server is ready.
    Opens the application URL in the default web browser.
    """
    url = f"http://127.0.0.1:{Config.PORT}/static/index.html"
    webbrowser.open(url)


if __name__ == "__main__":
    import uvicorn

    # Auto-open browser in separate thread (if enabled)
    if Config.AUTO_OPEN_BROWSER:
        threading.Timer(1.5, open_browser).start()

    uvicorn.run(
        "main:app",
        host=Config.HOST,
        port=Config.PORT,
        reload=Config.RELOAD
    )
