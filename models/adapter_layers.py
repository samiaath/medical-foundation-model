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

class ViTWithAdapters(nn.Module):
    """
    ViT with adapter layers inserted after each transformer block.
    Simplified implementation that adds adapters to the frozen backbone.
    """
    def __init__(self, num_tasks=3, adapter_reduction=4):
        super().__init__()
        from .vit_backbone import FrozenViTBackbone
        from .multi_task_head import MultiTaskHeads
        
        # Load frozen ViT backbone
        self.backbone = FrozenViTBackbone(pretrained=True)
        embed_dim = self.backbone.embed_dim
        
        # Add adapter layers (one per transformer block)
        # ViT-B/16 has 12 blocks
        self.adapters = nn.ModuleList([
            AdapterLayer(embed_dim, reduction_factor=adapter_reduction)
            for _ in range(12)
        ])
        
        # Task-specific heads
        task_configs = [
            {'name': 'ChestXray', 'num_classes': 14},
            {'name': 'BraTS', 'num_classes': 4},
            {'name': 'HAM10000', 'num_classes': 7}
        ]
        self.heads = MultiTaskHeads(embed_dim=embed_dim, task_configs=task_configs)
    
    def forward(self, x, task_id):
        # Get features from backbone
        features = self.backbone(x)  # [Batch, 197, 768]
        
        # Apply adapters (simplified - apply to all tokens)
        for adapter in self.adapters:
            features = adapter(features)
        
        # Extract CLS token
        cls_token = features[:, 0]  # [Batch, 768]
        
        # Task-specific head
        return self.heads(cls_token, task_id)

