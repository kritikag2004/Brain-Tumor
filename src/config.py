import os
import torch

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# Data hyperparameters
IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128
CHANNELS = 3
BATCH_SIZE = 8  # reduced for speed in dummy runs

# Training hyperparameters
EPOCHS = 10 
LEARNING_RATE = 0.001

# Random seed for reproducibility
SEED = 42

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Device configuration (GPU if available)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
