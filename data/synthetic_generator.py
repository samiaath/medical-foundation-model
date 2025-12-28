
import numpy as np
from PIL import Image, ImageDraw
import os
import random

def generate_synthetic_chestxray(size=(224, 224)):
    """Generates a fake Chest X-ray: A dark background with lighter lung-like blobs."""
    img = Image.new('L', size, color=20) # Dark gray background
    draw = ImageDraw.Draw(img)
    
    # Draw simple "lungs"
    w, h = size
    # Left lung
    draw.ellipse([w*0.1, h*0.1, w*0.45, h*0.8], fill=100, outline=120)
    # Right lung
    draw.ellipse([w*0.55, h*0.1, w*0.9, h*0.8], fill=100, outline=120)
    
    # Add random "pathology" (white spot)
    if random.random() > 0.5:
        x = random.randint(int(w*0.2), int(w*0.8))
        y = random.randint(int(h*0.2), int(h*0.8))
        r = random.randint(5, 20)
        draw.ellipse([x-r, y-r, x+r, y+r], fill=200)
        
    return img.convert('RGB')

def generate_synthetic_brain_mri(size=(224, 224)):
    """Generates a fake Brain MRI: A skull circle with brain matter and potential tumor."""
    img = Image.new('L', size, color=0)
    draw = ImageDraw.Draw(img)
    
    w, h = size
    # Skull
    draw.ellipse([w*0.1, h*0.1, w*0.9, h*0.9], outline=255, width=2)
    # Brain
    draw.ellipse([w*0.15, h*0.15, w*0.85, h*0.85], fill=50)
    
    # Tumor (Bright spot)
    if random.random() > 0.5:
        x = random.randint(int(w*0.3), int(w*0.7))
        y = random.randint(int(w*0.3), int(w*0.7))
        r = random.randint(10, 30)
        draw.ellipse([x-r, y-r, x+r, y+r], fill=220)
        
    return img.convert('RGB')

def generate_synthetic_skin_lesion(size=(224, 224)):
    """Generates a fake Skin Lesion: Skin tone background with a darker lesion."""
    # Skin tone approx
    img = Image.new('RGB', size, color=(235, 190, 150))
    draw = ImageDraw.Draw(img)
    
    w, h = size
    
    # Lesion (brown/red asymmetric blob)
    cw, ch = w//2, h//2
    points = []
    for angle in range(0, 360, 20):
        rad = np.radians(angle)
        dist = random.randint(30, 80)
        px = int(cw + np.cos(rad) * dist)
        py = int(ch + np.sin(rad) * dist)
        points.append((px, py))
    
    draw.polygon(points, fill=(100, 50, 30))
    
    return img

def create_synthetic_dataset(root_dir='./data', num_samples=20):
    """Creates a folder structure with synthetic images for all tasks."""
    print(f"Generating synthetic data in {root_dir}...")
    
    # 1. Chest X-ray
    xray_dir = os.path.join(root_dir, 'chestxray', 'images')
    os.makedirs(xray_dir, exist_ok=True)
    # create dummy csv
    with open(os.path.join(root_dir, 'chestxray', 'Data_Entry_2017.csv'), 'w') as f:
        f.write("Image Index,Finding Labels\n")
        for i in range(num_samples):
            fname = f"syn_xray_{i:03d}.png"
            img = generate_synthetic_chestxray()
            img.save(os.path.join(xray_dir, fname))
            # Random label
            label = "Effusion" if random.random() > 0.5 else "No Finding"
            f.write(f"{fname},{label}\n")
            
    # 2. BraTS (Simplified as 2D images for demo)
    brats_dir = os.path.join(root_dir, 'brats', 'images')
    os.makedirs(brats_dir, exist_ok=True)
    for i in range(num_samples):
        img = generate_synthetic_brain_mri()
        img.save(os.path.join(brats_dir, f"syn_brats_{i:03d}.png"))
        
    # 3. HAM10000
    ham_dir = os.path.join(root_dir, 'ham10000', 'images')
    os.makedirs(ham_dir, exist_ok=True)
    # create dummy csv
    with open(os.path.join(root_dir, 'ham10000', 'HAM10000_metadata.csv'), 'w') as f:
        f.write("image_id,dx\n")
        for i in range(num_samples):
            fname = f"syn_ski_{i:03d}"
            img = generate_synthetic_skin_lesion()
            img.save(os.path.join(ham_dir, f"{fname}.jpg"))
            f.write(f"{fname},mel\n") # All melanoma for simple testing
            
    print("Synthetic data generation complete.")

if __name__ == "__main__":
    create_synthetic_dataset()
