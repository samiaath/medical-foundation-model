import os
import subprocess
import sys

def install_kaggle():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])

def download_chestxray(dest_dir):
    print("Downloading ChestX-ray14 from Kaggle...")
    # Dataset ID Kaggle le plus courant pour NIH Chest X-ray
    subprocess.run(f"kaggle datasets download -d nih-chest-xrays/data -p {dest_dir} --unzip", shell=True)

def download_brats(dest_dir):
    print("Downloading BraTS2020...")
    # BraTS 2020 (nécessite souvent acceptation des termes, lien exemple)
    subprocess.run(f"kaggle datasets download -d awsaf49/brats20-dataset-training-validation -p {dest_dir} --unzip", shell=True)

def download_ham10000(dest_dir):
    print("Downloading HAM10000...")
    subprocess.run(f"kaggle datasets download -d kmader/skin-cancer-mnist-ham10000 -p {dest_dir} --unzip", shell=True)

if __name__ == "__main__":
    # Vérifier que kaggle.json est présent ou l'API key configurée
    print("Ensure you have your kaggle.json in ~/.kaggle/ or KAGGLE_USERNAME/KAGGLE_KEY env vars set.")
    
    base_data_dir = "./data"
    os.makedirs(base_data_dir, exist_ok=True)
    
    # Création des sous-dossiers
    for task in ['chestxray', 'brats', 'ham10000']:
        os.makedirs(os.path.join(base_data_dir, task), exist_ok=True)
    
    try:
        import kaggle
    except ImportError:
        install_kaggle()
        
    # Décommenter les lignes suivantes pour télécharger réellement (Attention: >100GB total)
    # download_chestxray(os.path.join(base_data_dir, 'chestxray'))
    # download_brats(os.path.join(base_data_dir, 'brats'))
    # download_ham10000(os.path.join(base_data_dir, 'ham10000'))
    
    print("Download scripts ready. Run specific functions to download.")
