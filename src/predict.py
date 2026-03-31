import argparse
import os
import torch
from torchvision import transforms
from PIL import Image
from src.model import BrainTumorCNN
from src import config

def predict_tumor(image_path, model_path=None):
    if not os.path.exists(image_path):
        print(f"Error: Image '{image_path}' not found.")
        return

    if model_path is None:
        model_path = os.path.join(config.MODEL_DIR, "best_model.pth")

    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found.")
        return

    model = BrainTumorCNN().to(config.DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_HEIGHT, config.IMAGE_WIDTH)),
        transforms.ToTensor(),
    ])

    # Load image
    image = Image.open(image_path).convert('RGB')
    tensor_image = transform(image).unsqueeze(0).to(config.DEVICE)

    # Predict
    with torch.no_grad():
        output = model(tensor_image)
        prob = torch.sigmoid(output).item()

    # ImageFolder assigns classes alphabetically. 'no' = 0, 'yes' = 1
    label = "Tumor Detected ('yes')" if prob > 0.5 else "No Tumor ('no')"
    confidence = prob if prob > 0.5 else (1 - prob)

    print(f"\n--- Prediction Results ---")
    print(f"Image: {image_path}")
    print(f"Result: {label}")
    print(f"Confidence: {confidence * 100:.2f}%\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict if an MRI scan contains a brain tumor.")
    parser.add_argument("--image", required=True, help="Path to the MRI image for prediction.")
    parser.add_argument("--model", help="Path to the trained PyTorch model.", default=None)
    args = parser.parse_args()

    predict_tumor(args.image, args.model)
