import torch
import torch.nn as nn

class VisualPromptModule(nn.Module):
    def __init__(self, num_prompts, embed_dim, num_tasks=1):
        super().__init__()
        self.num_prompts = num_prompts
        self.embed_dim = embed_dim
        self.num_tasks = num_tasks
        
        # Création des prompts apprenables : [Num_Tasks, Num_Prompts, Embed_Dim]
        # On utilise ParameterList ou un simple Parameter tensor
        self.prompts = nn.Parameter(torch.randn(num_tasks, num_prompts, embed_dim))
        
        # Initialisation "Xavier" pour une meilleure convergence
        nn.init.xavier_uniform_(self.prompts)

    def forward(self, x, task_id=0):
        # x: [Batch_Size, Embed_Dim] ou [Batch, Seq, Dim] ? 
        # Attention: Ce module doit insérer les prompts AVANT le backbone ViT idéalement, 
        # mais timm ne facilite pas toujours l'injection directe dans les tokens d'entrée après patch_embed.
        # Alternative standard : Concaténer au niveau des features si on ne peut pas modifier le forward du ViT facilement,
        # MAIS pour le "Visual Prompting" vrai, il faut l'ajouter aux patch embeddings.
        
        # Pour simplifier avec timm sans réécrire le ViT :
        # On suppose que l'input x est déjà patché ou on gère ça dans le modèle global.
        # Ici, on retourne juste le prompt correspondant à la tâche pour le batch.
        
        batch_size = x.shape[0]
        
        # Sélection du prompt pour la tâche spécifique
        # prompt_token: [1, Num_Prompts, Embed_Dim]
        task_prompt = self.prompts[task_id].unsqueeze(0)
        
        # Expansion pour tout le batch: [Batch_Size, Num_Prompts, Embed_Dim]
        batched_prompt = task_prompt.expand(batch_size, -1, -1)
        
        return batched_prompt
