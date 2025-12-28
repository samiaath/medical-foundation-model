import torch
import torch.nn as nn

class MultiTaskHeads(nn.Module):
    def __init__(self, embed_dim, task_configs):
        """
        task_configs: Liste de dicts ou tuples [{'name': 'ChestXray', 'num_classes': 14}, ...]
        """
        super().__init__()
        self.heads = nn.ModuleList()
        self.task_map = {}
        
        for idx, config in enumerate(task_configs):
            num_classes = config['num_classes']
            # Simple Linear Head pour la classification
            head = nn.Linear(embed_dim, num_classes)
            self.heads.append(head)
            self.task_map[idx] = config['name']
            
    def forward(self, x, task_id):
        # x: [Batch_Size, Embed_Dim] (CLS token output)
        return self.heads[task_id](x)
