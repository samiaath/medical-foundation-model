import torch
import torch.nn as nn

class AdapterLayer(nn.Module):
    def __init__(self, embed_dim, reduction_factor=4):
        super().__init__()
        self.down = nn.Linear(embed_dim, embed_dim // reduction_factor)
        self.act = nn.GELU()
        self.up = nn.Linear(embed_dim // reduction_factor, embed_dim)
        
        # Initialisation proche de zéro pour ne pas perturber le modèle au début
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        # x: [Batch, Tokens, Dim]
        identity = x
        x = self.down(x)
        x = self.act(x)
        x = self.up(x)
        return identity + x

# Pour l'intégration, il faudrait modifier le ViTBackbone pour insérer ceci dans chaque bloc.
# Cela demande souvent de monkey-patcher ou d'utiliser une librairie comme "Parameter-Efficient Transfer Learning" (PETL).
