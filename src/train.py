import os
import torch
import torch.nn as nn
import torch.optim as optim
from src.model import BrainTumorCNN
from src.data_loader import get_data_loaders
from src import config

def train():
    train_loader, val_loader = get_data_loaders()

    if train_loader is None or val_loader is None:
        print("Cannot train. Please ensure 'data/' has subdirectories with images.")
        return

    model = BrainTumorCNN().to(config.DEVICE)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    best_val_loss = float('inf')
    best_model_path = os.path.join(config.MODEL_DIR, "best_model.pth")

    print(f"Starting training on device: {config.DEVICE}")

    for epoch in range(config.EPOCHS):
        model.train()
        running_loss = 0.0
        
        for images, labels in train_loader:
            images = images.to(config.DEVICE)
            labels = labels.to(config.DEVICE).float().unsqueeze(1)
            
            # Forward
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(config.DEVICE)
                labels = labels.to(config.DEVICE).float().unsqueeze(1)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                
                # Accuracy calculation
                predicted = torch.sigmoid(outputs) > 0.5
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_loss = val_loss / len(val_loader.dataset)
        val_acc = 100 * correct / total
        
        print(f"Epoch [{epoch+1}/{config.EPOCHS}] - Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print("  --> Custom checkpoint saved!")

    final_model_path = os.path.join(config.MODEL_DIR, "final_model.pth")
    torch.save(model.state_dict(), final_model_path)
    print(f"Training completed. Final model saved to {final_model_path}")

if __name__ == '__main__':
    train()
