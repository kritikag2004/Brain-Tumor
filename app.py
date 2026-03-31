import os
import io
import torch
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import transforms

# Imports from our ML architecture
from src.model import BrainTumorCNN
from src import config

app = FastAPI(title="Brain Tumor CNN Web Interface")

# Setup directories for static files and templates
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Load the PyTorch Model Globally
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_model():
    global model
    model_path = os.path.join(config.MODEL_DIR, "best_model.pth")
    if os.path.exists(model_path):
        model = BrainTumorCNN().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print("Model loaded successfully into web server.")
    else:
        print(f"Warning: Model not found at {model_path}. Train the model first.")

load_model()

# Image Preprocessing Transformation
transform = transforms.Compose([
    transforms.Resize((config.IMAGE_HEIGHT, config.IMAGE_WIDTH)),
    transforms.ToTensor(),
])

@app.get("/", response_class=FileResponse)
async def read_root():
    """Serve the high-end animated home page."""
    return FileResponse(os.path.join(TEMPLATES_DIR, "index.html"))

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """API endpoint to receive an image and return the CNN prediction."""
    if model is None:
        return JSONResponse(status_code=500, content={"error": "Model inactive on server."})

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Preprocess logic
        tensor_image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(tensor_image)
            prob = torch.sigmoid(output).item()

        # Class formulation
        is_tumor = prob > 0.5
        label = "Tumor Detected" if is_tumor else "No Tumor / Healthy Profile"
        confidence = prob if is_tumor else (1 - prob)
        
        return {
            "prediction": label,
            "is_tumor": is_tumor,
            "confidence": f"{confidence * 100:.2f}%",
            "filename": file.filename
        }
        
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

if __name__ == "__main__":
    import uvicorn
    # Make sure this binds to port 8000
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
