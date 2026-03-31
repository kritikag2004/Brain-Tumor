import os
import urllib.request
import zipfile
import shutil
import ssl
from src import config

def download_and_extract_real_data():
    zip_url = "https://github.com/shankrsingh/Brain-Tumor-Detection/archive/refs/heads/master.zip"
    zip_path = os.path.join(config.BASE_DIR, "dataset.zip")
    extract_dir = os.path.join(config.BASE_DIR, "temp_data")

    print(f"Downloading real Brain Tumor Dataset from {zip_url}...")
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        with urllib.request.urlopen(zip_url, context=ctx) as response, open(zip_path, 'wb') as out_file:
            shutil.copyfileobj(response, out_file)
    except Exception as e:
        print(f"Failed to download dataset. Ensure you have internet connectivity. Error: {e}")
        return

    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)

    print("Hunting for 'yes' and 'no' folders to organize into 'data/'...")
    
    source_yes = None
    source_no = None
    
    # Recursively find 'yes' and 'no' folders
    for root, dirs, files in os.walk(extract_dir):
        if 'yes' in dirs and source_yes is None:
            source_yes = os.path.join(root, 'yes')
        if 'no' in dirs and source_no is None:
            source_no = os.path.join(root, 'no')

    if not source_yes or not source_no:
        print("Could not find both 'yes' and 'no' directories in the downloaded dataset.")
        return

    target_yes = os.path.join(config.DATA_DIR, "yes")
    target_no = os.path.join(config.DATA_DIR, "no")

    # Clear out old data
    if os.path.exists(config.DATA_DIR):
        shutil.rmtree(config.DATA_DIR)
        
    os.makedirs(target_yes, exist_ok=True)
    os.makedirs(target_no, exist_ok=True)

    # Move files
    for item in os.listdir(source_yes):
        if item.lower().endswith(('.png', '.jpg', '.jpeg', '.mri')):
            shutil.move(os.path.join(source_yes, item), os.path.join(target_yes, item))
            
    for item in os.listdir(source_no):
        if item.lower().endswith(('.png', '.jpg', '.jpeg', '.mri')):
            shutil.move(os.path.join(source_no, item), os.path.join(target_no, item))

    # Clean up
    print("Cleaning up temporary zip files...")
    if os.path.exists(zip_path):
        os.remove(zip_path)
    if os.path.exists(extract_dir):
        shutil.rmtree(extract_dir)

    print("Done! The real brain MRI scans have been loaded into 'data/yes' and 'data/no'.")

if __name__ == "__main__":
    download_and_extract_real_data()
