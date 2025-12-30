from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import base64, io, os
import webbrowser
import threading
import logging
from datetime import datetime

from models.emotion_model import GenericONNXModel
from utils.image_processing import preprocess_image

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Generic ONNX Model API", version="1.0.0")

# Security: Trusted hosts (optional, configure via env)
trusted_hosts = os.getenv("TRUSTED_HOSTS", "*").split(",")
if trusted_hosts != ["*"]:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=trusted_hosts)

# Maximum file size: 10MB (configurable via env)
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 10 * 1024 * 1024))  # 10MB in bytes

# CORS - Configure for production (use environment variables)
allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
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
    model_labels = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
    model = GenericONNXModel(model_path="models/mood_model.onnx", labels=model_labels)
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}", exc_info=True)
    model = None


@app.get("/")
async def root():
    return RedirectResponse(url="/static/index.html")


@app.post("/detect-emotion")
async def detect_emotion(file: UploadFile = File(...)):
    try:
        if model is None:
            logger.error("Model not loaded when attempting detection")
            raise HTTPException(status_code=500, detail="Model not loaded")

        # Validate file type
        allowed_types = ["image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif"]
        if not file.content_type or file.content_type not in allowed_types:
            logger.warning(f"Invalid file type uploaded: {file.content_type}")
            raise HTTPException(status_code=400, detail=f"File must be an image. Allowed types: {', '.join(allowed_types)}")

        logger.info(f"Processing image upload: {file.filename}")
        image_data = await file.read()
        
        if len(image_data) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        
        if len(image_data) > MAX_FILE_SIZE:
            logger.warning(f"File too large: {len(image_data)} bytes (max: {MAX_FILE_SIZE})")
            raise HTTPException(status_code=400, detail=f"File size exceeds maximum allowed size of {MAX_FILE_SIZE // (1024*1024)}MB")
        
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


@app.post("/detect-emotion-base64")
async def detect_emotion_base64(data: dict):
    try:
        if model is None:
            logger.error("Model not loaded when attempting base64 detection")
            raise HTTPException(status_code=500, detail="Model not loaded")

        if "image" not in data or not data["image"]:
            logger.warning("Base64 request missing image data")
            raise HTTPException(status_code=400, detail="No image provided")

        logger.info("Processing base64 image")
        try:
            image_str = data["image"].split(",")[1] if "," in data["image"] else data["image"]
            image_data = base64.b64decode(image_str)
        except Exception as e:
            logger.error(f"Failed to decode base64 image: {e}")
            raise HTTPException(status_code=400, detail="Invalid base64 image data")
        
        if len(image_data) == 0:
            raise HTTPException(status_code=400, detail="Empty image data")
        
        if len(image_data) > MAX_FILE_SIZE:
            logger.warning(f"Base64 image too large: {len(image_data)} bytes (max: {MAX_FILE_SIZE})")
            raise HTTPException(status_code=400, detail=f"Image size exceeds maximum allowed size of {MAX_FILE_SIZE // (1024*1024)}MB")
        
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
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/model-info")
async def model_info():
    if model is None:
        return {"model_loaded": False}
    info = model.get_model_info()
    return {
        "model_loaded": True,
        "input_shape": info["input_shape"],
        "labels": info["labels"]
    }


def open_browser():
    """Automatically open browser when server is ready"""
    url = "http://127.0.0.1:8000/static/index.html"
    webbrowser.open(url)


if __name__ == "__main__":
    import uvicorn

    # Auto-open browser in separate thread
    threading.Timer(1.5, open_browser).start()

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
