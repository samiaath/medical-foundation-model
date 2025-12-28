import torch
import torch.nn as nn
from .vit_backbone import FrozenViTBackbone
from .visual_prompt import VisualPromptModule
from .multi_task_head import MultiTaskHeads

class VisualPromptViT(nn.Module):
    def __init__(self, num_prompts=10, num_tasks=3, task_configs=None):
        super().__init__()
        
        if task_configs is None:
             task_configs = [
                {'name': 'ChestXray', 'num_classes': 14},
                {'name': 'BraTS', 'num_classes': 4}, # Classification simplifiée ou segmentation pixel-wise (ici classification pour l'exemple architectural)
                {'name': 'HAM10000', 'num_classes': 7}
            ]
        
        # 1. Backbone
        self.backbone = FrozenViTBackbone()
        embed_dim = self.backbone.embed_dim
        
        # 2. Prompts
        self.prompt_learner = VisualPromptModule(num_prompts=num_prompts, embed_dim=embed_dim, num_tasks=num_tasks)
        
        # 3. Heads
        self.heads = MultiTaskHeads(embed_dim=embed_dim, task_configs=task_configs)
        
    def forward(self, x, task_id):
        # Injection des prompts
        # Note: Cette implémentation suppose qu'on puisse injecter dans le forward du backbone via concaténation
        # Comme timm forward_features prend l'image, on doit ruser un peu ou modifier l'appel.
        # La méthode propre avec timm est d'intercepter patch_embed.
        # ICI : Pour une implémentation simplifiée et robuste, on va utiliser le fait que 
        # timm permet parfois de passer des embeddings, mais sinon on doit patcher la méthode forward.
        
        # APPROCHE PRAGMATIQUE : 
        # On extrait les patch embeddings manuellement si nécessaire, ou on utilise un wrapper.
        # Pour cet exemple pédagogique, on va montrer comment on le ferait SI on avait accès direct.
        # Mais comme self.backbone.model est un ViT timm, on va faire :
        
        b = x.shape[0]
        
        # 1. Patch Embeddings
        x = self.backbone.model.patch_embed(x) # [B, N, D]
        
        # 2. Add CLS token
        cls_token = self.backbone.model.cls_token.expand(b, -1, -1)
        
        # 3. Get Prompts
        prompts = self.prompt_learner(x, task_id) # [B, P, D]
        
        # 4. Concatenate: [CLS, Prompts, Patches] instead of [CLS, Patches]
        # Attention: position embeddings de timm sont pour [CLS, Patches].
        # Si on ajoute des prompts, il faut gérer les PosEmbeds.
        # Souvent en Visual Prompting, on ajoute les Prompts APRES les PosEmbeds des patches,
        # ou on apprend des PosEmbeds pour les prompts.
        
        # On ajoute les PosEmbeds aux patches originaux d'abord
        x = self.backbone.model._pos_embed(x) # [B, N, D] (CLS inclus méthode privée timm parfois complexe)
        # TIMM update: _pos_embed gère souvent le CLS.
        # Simplification pour le code : On assume que l'injection se fait simplement par concaténation
        # et que le Transformer gère la séquence plus longue.
        
        token_input = torch.cat((cls_token, prompts, x), dim=1)
        
        # 5. Transformer Encoder
        # self.backbone.model.blocks est le stack de blocks
        x = self.backbone.model.blocks(token_input)
        x = self.backbone.model.norm(x)
        
        # 6. Extract CLS (index 0)
        cls_out = x[:, 0]
        
        # 7. Classification
        logits = self.heads(cls_out, task_id)
        
        return logits
