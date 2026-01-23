#from Lakshmi Prasad
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

import os, shutil, zipfile, json, time, math
from PIL import Image, ImageDraw, ImageFont
import cv2
from ultralytics import YOLO
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

# ---------------- LOGGING ----------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ---------------- APP ----------------
app = FastAPI(
    title="Rural Road AI - Pothole & Crack Detection",
    description="Using YOUR custom YOLOv8_Small_RDD.pt weights for road damage detection",
    version="3.1"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- DIRECTORIES ----------------
BASE_DIR = os.getcwd()
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
EXTRACT_DIR = os.path.join(BASE_DIR, "extracted")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
RESULT_DIR = os.path.join(OUTPUT_DIR, "results")

for d in [UPLOAD_DIR, EXTRACT_DIR, RESULT_DIR]:
    os.makedirs(d, exist_ok=True)

app.mount("/results", StaticFiles(directory=RESULT_DIR), name="results")
app.mount("/download", StaticFiles(directory=OUTPUT_DIR), name="download")

# ---------------- LOAD YOUR SPECIFIC WEIGHTS ----------------
MODEL_PATH = "weights/YOLOv8_Small_RDD.pt"

logger.info("=" * 60)
logger.info(f"🚀 LOADING YOUR CUSTOM WEIGHTS: {MODEL_PATH}")
logger.info("=" * 60)

try:
    # Load YOUR specific weights
    model = YOLO(MODEL_PATH)
    
    # Get the actual classes from YOUR weights file
    model_classes = {}
    if hasattr(model, 'names') and model.names:
        model_classes = model.names
    elif hasattr(model.model, 'names') and model.model.names:
        model_classes = model.model.names
    
    logger.info(f"✅ YOUR Model loaded successfully!")
    logger.info(f"📋 Number of classes: {len(model_classes)}")
    logger.info(f"🔍 Classes found: {model_classes}")
    
    # Test the model with a dummy inference to verify it works
    dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
    _ = model(dummy_img, verbose=False)
    logger.info("✅ Model inference test passed")
    
except Exception as e:
    logger.error(f"❌ FAILED to load YOUR weights: {e}")
    raise RuntimeError(f"Could not load {MODEL_PATH}")

# Map YOUR model classes to readable names
CLASS_MAPPING = {}
for idx, class_name in model_classes.items():
    class_name_lower = str(class_name).lower()
    
    if any(x in class_name_lower for x in ['pothole', 'hole', 'pot', 'potholes']):
        CLASS_MAPPING[idx] = "pothole"
    elif any(x in class_name_lower for x in ['longitudinal', 'long', 'longi']):
        CLASS_MAPPING[idx] = "longitudinal_crack"
    elif any(x in class_name_lower for x in ['transverse', 'trans', 'transv']):
        CLASS_MAPPING[idx] = "transverse_crack"
    elif any(x in class_name_lower for x in ['alligator', 'croc', 'mesh']):
        CLASS_MAPPING[idx] = "alligator_crack"
    else:
        CLASS_MAPPING[idx] = str(class_name).replace(" ", "_").lower()

logger.info(f"🗺️ Class mapping: {CLASS_MAPPING}")

# ---------------- DAMAGE TYPE CONFIGURATION ----------------
DAMAGE_CONFIG = {
    "pothole": {
        "color": "#FF00FF",  # Magenta
        "min_area": 300,
        "max_area": 50000,
        "aspect_range": (0.3, 3.0),
        "min_confidence": 0.25,  # Lowered for better detection
        "severity_factor": 2.0
    },
    "longitudinal_crack": {
        "color": "#FFA500",  # Orange
        "min_area": 100,  # Reduced minimum area
        "max_area": 30000,
        "aspect_range": (1.5, 20.0),  # Wider range
        "min_confidence": 0.20,  # Lowered for better detection
        "severity_factor": 1.5
    },
    "transverse_crack": {
        "color": "#00FF00",  # Green
        "min_area": 100,  # Reduced minimum area
        "max_area": 20000,
        "aspect_range": (0.1, 3.0),  # Wider range
        "min_confidence": 0.20,  # Lowered for better detection
        "severity_factor": 1.5
    },
    "alligator_crack": {
        "color": "#FF0000",  # Red
        "min_area": 400,  # Reduced minimum area
        "max_area": 40000,
        "aspect_range": (0.4, 3.0),  # Wider range
        "min_confidence": 0.20,  # Lowered for better detection
        "severity_factor": 1.8
    }
}

# ---------------- ENHANCE IMAGE FOR BETTER DETECTION ----------------
def enhance_for_detection(img_path: str) -> np.ndarray:
    """Preprocess image specifically for road damage detection"""
    try:
        # Read image
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Cannot read image: {img_path}")
        
        original_h, original_w = img.shape[:2]
        
        # Resize to optimal size for YOLOv8 (640x640 while maintaining aspect ratio)
        target_size = 640
        scale = target_size / max(original_h, original_w)
        new_h, new_w = int(original_h * scale), int(original_w * scale)
        
        if scale != 1.0:
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Enhance contrast for crack visibility
        if img.shape[2] == 3:  # Color image
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))  # Increased clipLimit
            l = clahe.apply(l)
            lab = cv2.merge([l, a, b])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Mild sharpening for edge enhancement
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]]) / 1.0
        img = cv2.filter2D(img, -1, kernel)
        
        # Denoise to reduce false positives
        img = cv2.fastNlMeansDenoisingColored(img, None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21)
        
        return img, (original_h, original_w), scale
        
    except Exception as e:
        logger.error(f"Error enhancing image {img_path}: {e}")
        # Fallback: read without enhancement
        img = cv2.imread(img_path)
        if img is not None:
            return img, img.shape[:2], 1.0
        raise

# ---------------- VALIDATE DETECTION ----------------
def validate_detection(box, class_id: int, img_size: Tuple[int, int], scale: float = 1.0) -> Optional[Dict]:
    """Validate if detection from YOUR model is valid"""
    try:
        # Get coordinates (scale back to original if needed)
        x1, y1, x2, y2 = [int(coord / scale) for coord in box.xyxy[0].tolist()]
        confidence = float(box.conf[0])
        
        # Get damage type from mapping
        damage_type = CLASS_MAPPING.get(class_id, f"class_{class_id}")
        
        # Get configuration for this damage type
        config = DAMAGE_CONFIG.get(damage_type, DAMAGE_CONFIG["pothole"])
        
        # Calculate dimensions
        width = x2 - x1
        height = y2 - y1
        area = width * height
        img_h, img_w = img_size
        
        # Skip if too small or too large
        if area < config["min_area"]:
            return None
        
        # Check if box is within image bounds
        if x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
            return None
        
        # Check aspect ratio
        if height > 0:
            aspect_ratio = width / height
            min_aspect, max_aspect = config["aspect_range"]
            if not (min_aspect <= aspect_ratio <= max_aspect):
                return None
        
        # Check confidence
        if confidence < config["min_confidence"]:
            return None
        
        # Calculate severity
        severity_score = calculate_severity_score(damage_type, width, height, area, confidence)
        severity = "HIGH" if severity_score > 0.7 else "MEDIUM" if severity_score > 0.4 else "LOW"
        
        return {
            "type": damage_type,
            "original_class_id": class_id,
            "original_class_name": model_classes.get(class_id, f"class_{class_id}"),
            "confidence": round(confidence, 3),
            "bbox": {
                "x": x1,
                "y": y1,
                "width": width,
                "height": height
            },
            "area": area,
            "severity": severity,
            "severity_score": round(severity_score, 3)
        }
        
    except Exception as e:
        logger.error(f"Error validating detection: {e}")
        return None

def calculate_severity_score(damage_type: str, width: int, height: int, area: int, confidence: float) -> float:
    """Calculate severity score (0-1)"""
    # Base score from confidence
    score = confidence * 0.6
    
    # Add area contribution (normalized)
    max_area = DAMAGE_CONFIG.get(damage_type, DAMAGE_CONFIG["pothole"])["max_area"]
    if max_area > 0:
        area_score = min(area / max_area, 1.0) * 0.4
    else:
        area_score = 0
    
    total_score = score + area_score
    return min(total_score, 1.0)  # Cap at 1.0

# ---------------- PROCESS SINGLE IMAGE ----------------
def process_single_image(img_path: str, conf_threshold: float = 0.25) -> Tuple[List[Dict], Image.Image, float]:
    """Process image using YOUR specific model"""
    start_time = time.time()
    
    try:
        # Enhance image for better detection
        enhanced_img, original_size, scale = enhance_for_detection(img_path)
        
        # Run YOUR model with optimal settings
        results = model(
            enhanced_img,
            conf=conf_threshold,  # Use provided threshold
            iou=0.45,
            agnostic_nms=True,
            augment=True,  # Use augmentation for better accuracy
            verbose=False
        )[0]
        
        detections = []
        
        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                class_id = int(box.cls[0])
                detection_data = validate_detection(box, class_id, original_size, scale)
                
                if detection_data:
                    detections.append(detection_data)
        
        # Load original image for annotation
        original_img = Image.open(img_path).convert("RGB")
        
        processing_time = time.time() - start_time
        return detections, original_img, processing_time
        
    except Exception as e:
        logger.error(f"Error processing image {img_path}: {e}")
        return [], None, time.time() - start_time

# ---------------- DRAW DETECTIONS ----------------
def draw_detections(img: Image.Image, detections: List[Dict]) -> Image.Image:
    """Draw detections from YOUR model on image"""
    if not detections:
        return img
    
    draw = ImageDraw.Draw(img)
    
    # Define severity colors
    severity_colors = {
        "HIGH": "#FF0000",    # Red
        "MEDIUM": "#FFA500",  # Orange
        "LOW": "#FFFF00"      # Yellow
    }
    
    for det in detections:
        bbox = det["bbox"]
        damage_type = det["type"]
        confidence = det["confidence"]
        severity = det["severity"]
        
        x1, y1 = bbox["x"], bbox["y"]
        x2, y2 = x1 + bbox["width"], y1 + bbox["height"]
        
        # Get color based on damage type
        color = DAMAGE_CONFIG.get(damage_type, {}).get("color", "#FF00FF")
        
        # Draw bounding box
        thickness = 4 if severity == "HIGH" else 3 if severity == "MEDIUM" else 2
        draw.rectangle([x1, y1, x2, y2], outline=color, width=thickness)
        
        # Create label
        type_display = damage_type.replace('_', ' ').title()
        label = f"{type_display} {confidence:.0%}"
        
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except:
            font = ImageFont.load_default()
        
        # Draw label background
        text_bbox = draw.textbbox((x1, y1 - 20), label, font=font)
        draw.rectangle(text_bbox, fill=color)
        
        # Draw label text
        draw.text((x1, y1 - 20), label, fill="white", font=font)
        
        # Draw severity indicator
        severity_color = severity_colors.get(severity, "#FFFFFF")
        draw.ellipse([x1-6, y1-6, x1+6, y1+6], fill=severity_color, outline=severity_color)
    
    return img

# ---------------- PROCESS ZIP FILE ----------------
def process_zip(zip_path: str, village: str, conf: float = 0.25):
    """Process ZIP file using YOUR specific model"""
    logger.info("=" * 60)
    logger.info(f"🚀 STARTING BATCH PROCESSING")
    logger.info(f"📦 ZIP: {os.path.basename(zip_path)}")
    logger.info(f"🏘️ Village: {village}")
    logger.info(f"🎯 Confidence threshold: {conf}")
    logger.info("=" * 60)
    
    # Clean directories
    shutil.rmtree(EXTRACT_DIR, ignore_errors=True)
    shutil.rmtree(RESULT_DIR, ignore_errors=True)
    os.makedirs(EXTRACT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)
    
    # Extract ZIP
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(EXTRACT_DIR)
    
    # Find images
    images = []
    for root, dirs, files in os.walk(EXTRACT_DIR):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                images.append(os.path.join(root, file))
    
    logger.info(f"📸 Found {len(images)} images")
    
    # Statistics
    stats = {
        "total_images": len(images),
        "images_with_detections": 0,
        "total_detections": 0,
        "detections_by_type": {},
        "processing_times": [],
        "model_used": os.path.basename(MODEL_PATH),
        "model_classes": model_classes
    }
    
    # Process each image
    for idx, img_path in enumerate(images, 1):
        img_name = os.path.basename(img_path)
        logger.info(f"[{idx}/{len(images)}] Processing: {img_name}")
        
        # Process with YOUR model
        detections, original_img, proc_time = process_single_image(img_path, conf)
        
        if original_img:
            # Update stats
            stats["processing_times"].append(proc_time)
            
            if detections:
                stats["images_with_detections"] += 1
                stats["total_detections"] += len(detections)
                
                for det in detections:
                    det_type = det["type"]
                    stats["detections_by_type"][det_type] = stats["detections_by_type"].get(det_type, 0) + 1
                
                damage_types = ", ".join(set(d['type'] for d in detections))
                logger.info(f"  ✅ Found {len(detections)} damage(s): {damage_types}")
            else:
                logger.info(f"  ⚠️  No damages detected")
            
            # Draw and save
            annotated_img = draw_detections(original_img.copy(), detections)
            output_path = os.path.join(RESULT_DIR, img_name)
            annotated_img.save(output_path)
            
            # Save JSON results
            result_data = {
                "image": img_name,
                "village": village,
                "model": f"YOLOv8_Small_RDD (Your Custom Model)",
                "confidence_threshold": conf,
                "detections": detections,
                "detection_count": len(detections),
                "processing_time": round(proc_time, 3),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            
            json_path = os.path.join(RESULT_DIR, f"{os.path.splitext(img_name)[0]}.json")
            with open(json_path, "w") as f:
                json.dump(result_data, f, indent=2)
    
    # Calculate final statistics
    stats["detection_rate"] = round((stats["images_with_detections"] / max(stats["total_images"], 1)) * 100, 1)
    stats["avg_processing_time"] = round(np.mean(stats["processing_times"]), 3) if stats["processing_times"] else 0
    stats["total_processing_time"] = round(sum(stats["processing_times"]), 2)
    
    # Save statistics
    stats_path = os.path.join(RESULT_DIR, "processing_statistics.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    
    # Create summary report
    summary_md = f"""# Road Damage Detection Report

## Model Information
- **Model**: {stats['model_used']}
- **Village**: {village}
- **Processing Date**: {time.strftime('%Y-%m-%d')}
- **Confidence Threshold**: {conf}

## Results Summary
- **Total Images Processed**: {stats['total_images']}
- **Images with Detections**: {stats['images_with_detections']}
- **Detection Rate**: {stats['detection_rate']}%
- **Total Damage Instances**: {stats['total_detections']}

## Damage Type Distribution
"""
    
    for damage_type, count in stats["detections_by_type"].items():
        summary_md += f"- **{damage_type.replace('_', ' ').title()}**: {count}\n"
    
    summary_md += f"""
## Performance
- **Average Processing Time**: {stats['avg_processing_time']} seconds/image
- **Total Processing Time**: {stats['total_processing_time']} seconds

## Model Details
- **Number of Classes**: {len(model_classes)}
- **Classes**: {model_classes}
"""
    
    summary_path = os.path.join(RESULT_DIR, "summary_report.md")
    with open(summary_path, "w") as f:
        f.write(summary_md)
    
    # Create results ZIP
    zip_out = os.path.join(OUTPUT_DIR, f"results_{village}_{time.strftime('%Y%m%d_%H%M%S')}.zip")
    with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in os.listdir(RESULT_DIR):
            zf.write(os.path.join(RESULT_DIR, file), file)
    
    logger.info("=" * 60)
    logger.info("✅ PROCESSING COMPLETE")
    logger.info(f"📊 Detection Rate: {stats['detection_rate']}%")
    logger.info(f"🔍 Total Detections: {stats['total_detections']}")
    logger.info("=" * 60)
    
    return zip_out, stats

# ---------------- STREAMING PROCESSING ----------------
def process_zip_stream(zip_path: str, village: str, conf: float = 0.25):
    """Stream processing for real-time updates"""
    shutil.rmtree(EXTRACT_DIR, ignore_errors=True)
    shutil.rmtree(RESULT_DIR, ignore_errors=True)
    os.makedirs(EXTRACT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)
    
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(EXTRACT_DIR)
    
    images = []
    for root, dirs, files in os.walk(EXTRACT_DIR):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                images.append(os.path.join(root, file))
    
    def gen():
        total_images = len(images)
        for idx, img_path in enumerate(images, 1):
            img_name = os.path.basename(img_path)
            
            # Process image
            detections, _, _ = process_single_image(img_path, conf)
            
            yield json.dumps({
                "index": idx,
                "total": total_images,
                "image": img_name,
                "damages_found": len(detections),
                "damage_types": list(set(d["type"] for d in detections)),
                "status": "processing",
                "progress": round((idx / total_images) * 100, 1)
            }) + "\n"
        
        # Final summary
        yield json.dumps({
            "status": "complete",
            "total_images": total_images,
            "message": f"Processed {total_images} images"
        }) + "\n"
    
    return gen()

# ---------------- API ENDPOINTS ----------------
@app.post("/analyze-zip")
async def analyze_zip(
    zip_file: UploadFile = File(...),
    village_name: str = Form("Unknown"),
    confidence_threshold: float = Form(0.25)
):
    """Main endpoint for processing ZIP files - uses YOUR custom weights"""
    # Save uploaded file
    zip_path = os.path.join(UPLOAD_DIR, zip_file.filename)
    with open(zip_path, "wb") as f:
        shutil.copyfileobj(zip_file.file, f)
    
    # Process using YOUR model
    zip_out, stats = await run_in_threadpool(
        process_zip, zip_path, village_name, confidence_threshold
    )
    
    return FileResponse(
        zip_out,
        filename=f"road_damage_results_{village_name}.zip",
        media_type="application/zip",
        headers={
            "X-Model-Used": os.path.basename(MODEL_PATH),
            "X-Images-Processed": str(stats["total_images"]),
            "X-Detection-Rate": f"{stats['detection_rate']}%",
            "X-Total-Detections": str(stats["total_detections"]),
            "X-Confidence-Threshold": str(confidence_threshold)
        }
    )

@app.post("/analyze-zip-stream")
async def analyze_zip_stream(
    zip_file: UploadFile = File(...),
    village_name: str = Form("Unknown"),
    confidence_threshold: float = Form(0.25)
):
    """Streaming API for real-time processing updates"""
    zip_path = os.path.join(UPLOAD_DIR, zip_file.filename)
    with open(zip_path, "wb") as f:
        shutil.copyfileobj(zip_file.file, f)
    
    gen = await run_in_threadpool(
        process_zip_stream, zip_path, village_name, confidence_threshold
    )
    return StreamingResponse(gen, media_type="application/json")

@app.post("/test-image")
async def test_image(
    image: UploadFile = File(...),
    confidence_threshold: float = Form(0.25)
):
    """Test YOUR model on a single image"""
    # Save image
    img_path = os.path.join(UPLOAD_DIR, image.filename)
    with open(img_path, "wb") as f:
        shutil.copyfileobj(image.file, f)
    
    # Process with YOUR model
    detections, original_img, proc_time = await run_in_threadpool(
        process_single_image, img_path, confidence_threshold
    )
    
    if original_img:
        # Create annotated image
        annotated_img = draw_detections(original_img.copy(), detections)
        result_filename = f"test_result_{image.filename}"
        result_path = os.path.join(RESULT_DIR, result_filename)
        annotated_img.save(result_path)
        
        result_url = f"/results/{result_filename}"
    else:
        result_url = None
    
    return {
        "model": "YOUR YOLOv8_Small_RDD.pt",
        "image": image.filename,
        "detections": detections,
        "detection_count": len(detections),
        "processing_time_sec": round(proc_time, 3),
        "confidence_threshold": confidence_threshold,
        "result_image_url": result_url,
        "model_classes": model_classes,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

@app.get("/model-info")
async def model_info():
    """Get detailed information about YOUR loaded model"""
    return {
        "model": "YOUR CUSTOM MODEL",
        "weights_file": MODEL_PATH,
        "loaded_successfully": model is not None,
        "classes": model_classes,
        "number_of_classes": len(model_classes),
        "class_mapping": CLASS_MAPPING,
        "detection_types": list(DAMAGE_CONFIG.keys()),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "service": "Road Damage Detection API",
        "version": "3.1",
        "model": os.path.basename(MODEL_PATH),
        "description": f"Using YOUR custom weights: {MODEL_PATH}",
        "status": "Model loaded successfully" if model else "Model failed to load",
        "model_classes": model_classes,
        "endpoints": {
            "POST /analyze-zip": "Process ZIP file of road images",
            "POST /analyze-zip-stream": "Stream processing results",
            "POST /test-image": "Test on single image",
            "GET /model-info": "Get model details",
            "GET /health": "Health check"
        }
    }

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy" if model else "error",
        "model_loaded": model is not None,
        "weights_file": MODEL_PATH,
        "classes_loaded": len(model_classes),
        "classes": model_classes,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

# Startup message
@app.on_event("startup")
async def startup_event():
    logger.info("=" * 60)
    logger.info(f"✅ API STARTED SUCCESSFULLY")
    logger.info(f"🔧 Using YOUR weights: {MODEL_PATH}")
    logger.info(f"📊 Model classes: {model_classes}")
    logger.info(f"🌐 API running at: http://localhost:8000")
    logger.info(f"📋 Available at: http://localhost:8000/docs")
    logger.info("=" * 60)

# Run the application
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
