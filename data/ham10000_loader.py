import torch
from torch.utils.data import Dataset
import pandas as pd
import os
from PIL import Image
from torchvision import transforms

class HAM10000Dataset(Dataset):
    def __init__(self, data_dir, csv_file, transform=None):
        self.data_dir = data_dir
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        
        # Mapping des 7 classes de lésions
        self.classes = {
            'nv': 0, 'mel': 1, 'bkl': 2, 'bcc': 3, 'akiec': 4, 'vasc': 5, 'df': 6
        }
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['image_id']
        # HAM10000 images are usually in HAM10000_images_part_1/ and part_2/
        # We assume they are merged or we check both.
        
        img_path = os.path.join(self.data_dir, img_name + '.jpg')
        if not os.path.exists(img_path):
             # Check 'images' subdir (common in some datasets or synthetic setup)
             img_path_subdir = os.path.join(self.data_dir, 'images', img_name + '.jpg')
             if os.path.exists(img_path_subdir):
                 img_path = img_path_subdir
             
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        label = self.classes[row['dx']]
        
        return image, label

def get_ham10000_loader(data_dir, batch_size=32):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    # Assumption on csv location
    dataset = HAM10000Dataset(data_dir, os.path.join(data_dir, 'HAM10000_metadata.csv'), transform=transform)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
