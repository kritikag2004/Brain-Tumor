import os
import numpy as np
from PIL import Image
from src import config

def generate_dummy_data(num_images=20):
    print("Generating simulated MRI brain scans...")
    
    yes_dir = os.path.join(config.DATA_DIR, 'yes')
    no_dir = os.path.join(config.DATA_DIR, 'no')
    
    os.makedirs(yes_dir, exist_ok=True)
    os.makedirs(no_dir, exist_ok=True)
    
    for i in range(num_images):
        # Create noisy grayscale-like 128x128 images
        noise_yes = np.random.randint(50, 255, (128, 128, 3), dtype=np.uint8)
        yes_img = Image.fromarray(noise_yes)
        yes_img.save(os.path.join(yes_dir, f'dummy_tumor_{i}.jpg'))
        
        noise_no = np.random.randint(0, 150, (128, 128, 3), dtype=np.uint8)
        no_img = Image.fromarray(noise_no)
        no_img.save(os.path.join(no_dir, f'dummy_healthy_{i}.jpg'))

    print(f"Generated {num_images} images in 'data/yes' and {num_images} in 'data/no'.")

if __name__ == '__main__':
    generate_dummy_data()
