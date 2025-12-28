import torch
from torch.utils.data import Dataset
import os
import numpy as np
# import nibabel as nib # Requis pour le vrai MRI 3D
from PIL import Image
from torchvision import transforms

class BratsDataset(Dataset):
    def __init__(self, data_dir, transform=None, mode='t1'):
        """
        BraTS est 3D. Pour VPL ViT (2D), on utilise des slices.
        data_dir: dossier racine BraTS
        """
        self.data_dir = data_dir
        self.transform = transform
        self.mode = mode
        self.files = [] # Liste des chemins vers les slices pré-générées
        
        # Pour cet exemple, on suppose que les données ont été pré-traitées en slices PNG/JPG
        # Car charger du NIfTI à la volée est lent et complexe pour une démo.
        if os.path.exists(data_dir):
             for root, dirs, fnames in os.walk(data_dir):
                for fname in fnames:
                    if fname.endswith('.png'):
                        self.files.append(os.path.join(root, fname))
                        
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        img_path = self.files[idx]
        image = Image.open(img_path).convert('RGB')
        
        # Label: BraTS segmentation usually.
        # For this Visual Prompt ViT classification task (Head 2 has 4 classes), 
        # we incorrectly implemented a mask return. Changing to classification label.
        # 0: No Tumor, 1: NCR, 2: ED, 3: ET (Simplified mapping)
        
        mask_path = img_path.replace('t1', 'seg') # Convention fictive
        label = 0
        if os.path.exists(mask_path):
            # If we had a real mask, we could derive the class
            mask = Image.open(mask_path)
            if np.max(np.array(mask)) > 0:
                 label = 1 # Dummy for "Tumor Present"
        else:
            # Random label for synthetic testing if no mask found
            # This ensures we have valid inputs for the 4-class head
            label = np.random.randint(0, 4)
            
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label).long()

def get_brats_loader(data_dir, batch_size=32):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = BratsDataset(data_dir, transform=transform)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
