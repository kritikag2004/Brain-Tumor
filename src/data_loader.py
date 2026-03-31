import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from src import config
import torch

def get_data_loaders(data_dir=config.DATA_DIR):
    if not os.path.exists(data_dir) or not os.listdir(data_dir):
        print(f"Warning: Data directory '{data_dir}' is empty.")
        return None, None

    # Transformation to apply to our images
    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_HEIGHT, config.IMAGE_WIDTH)),
        transforms.ToTensor(),
    ])

    try:
        # Load from directory
        dataset = datasets.ImageFolder(data_dir, transform=transform)
    except Exception as e:
        print(f"Could not load ImageFolder (perhaps no class subdirectories exist?): {e}")
        return None, None
        
    if len(dataset) == 0:
        print("Dataset is found but empty.")
        return None, None

    # Split dataset 80/20
    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size

    # Fallback to small sets for demo sizes
    if val_size == 0 and train_size > 0:
        val_size = 1
        train_size = len(dataset) - 1

    generator = torch.Generator().manual_seed(config.SEED)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(dataset=train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    return train_loader, val_loader
