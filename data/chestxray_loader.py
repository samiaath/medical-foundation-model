import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import os
from torchvision import transforms

class ChestXrayDataset(Dataset):
    def __init__(self, data_dir, csv_file, transform=None, split='train'):
        """
        data_dir: Chemin vers les images
        csv_file: Chemin vers Data_Entry_2017.csv
        """
        self.data_dir = data_dir
        self.transform = transform
        self.df = pd.read_csv(csv_file)
        
        # Filtrage simple pour l'exemple (train/val split à faire sérieusement)
        # Ici on assume que le split est géré en amont ou via un fichier train_val_list.txt
        
        self.labels_list = [
            'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 
            'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 
            'Pleural_Thickening', 'Hernia'
        ]
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['Image Index']
        img_path = os.path.join(self.data_dir, 'images', img_name) # Structure typique NIH
        
        # Gestion si les images sont dans des sous-dossiers images_001, etc.
        # Pour l'instant, on suppose un dossier plat ou mappé.
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        # Multi-hot encoding
        labels = torch.zeros(len(self.labels_list))
        for i, pathology in enumerate(self.labels_list):
            if pathology in row['Finding Labels']:
                labels[i] = 1.0
                
        return image, labels

def get_chestxray_loader(data_dir, batch_size=32, split='train'):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    # Assumer un CSV standard présent
    dataset = ChestXrayDataset(data_dir, os.path.join(data_dir, 'Data_Entry_2017.csv'), transform=transform, split=split)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=(split=='train'), num_workers=4)
