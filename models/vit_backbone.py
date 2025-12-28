import torch
import torch.nn as nn
import timm

class FrozenViTBackbone(nn.Module):
    def __init__(self, model_name='vit_base_patch16_224', pretrained=True):
        super().__init__()
        # Charger le modèle ViT pré-entraîné via timm
        print(f"Loading {model_name} (pretrained={pretrained})...")
        self.model = timm.create_model(model_name, pretrained=pretrained)
        
        # Supprimer la tête de classification originale (on utilisera nos propres têtes)
        self.model.reset_classifier(0)
        
        # Geler tous les paramètres (Freeze)
        for param in self.model.parameters():
            param.requires_grad = False
            
    def forward(self, x):
        # Utiliser forward_features pour récupérer les tokens sans la classification
        return self.model.forward_features(x)

    @property
    def embed_dim(self):
        return self.model.embed_dim
