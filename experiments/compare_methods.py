"""
Comparison script for different adaptation methods:
1. Fine-tuning (full model)
2. Visual Prompt Learning
3. Adapter Layers

This script trains all three methods and compares:
- Performance (AUC, F1, Accuracy)
- Training efficiency (time, memory)
- Parameter efficiency (trainable params)
"""

import torch
import torch.nn as nn
import time
import os
import sys
import argparse
import pandas as pd
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.model_factory import VisualPromptViT
from models.vit_backbone import FrozenViTBackbone
from models.multi_task_head import MultiTaskHeads
from models.adapter_layers import ViTWithAdapters
from data.chestxray_loader import get_chestxray_loader
from data.brats_loader import get_brats_loader
from data.ham10000_loader import get_ham10000_loader
from evaluation.metrics import calculate_metrics

def count_parameters(model):
    """Count trainable and total parameters."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def train_and_evaluate(model, dataloaders, task_names, method_name, args, device):
    """Train a model and return metrics."""
    print(f"\n{'='*60}")
    print(f"Training: {method_name}")
    print(f"{'='*60}")
    
    # Count parameters
    total_params, trainable_params = count_parameters(model)
    param_efficiency = (trainable_params / total_params) * 100
    
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Parameter Efficiency: {param_efficiency:.2f}%")
    
    # Setup optimizer and loss
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr
    )
    
    criteria = {
        'multi_label': nn.BCEWithLogitsLoss(),
        'classification': nn.CrossEntropyLoss()
    }
    
    # Training
    start_time = time.time()
    
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        
        for task_id, (name, loader) in enumerate(zip(task_names, dataloaders)):
            task_loss = 0.0
            steps = 0
            
            for images, labels in tqdm(loader, desc=f"{method_name} - Epoch {epoch+1} - {name}"):
                images = images.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                
                # Forward
                logits = model(images, task_id)
                
                # Loss
                if name == 'ChestXray':
                    loss = criteria['multi_label'](logits, labels.float())
                else:
                    if len(labels.shape) > 1 and labels.shape[1] > 1:
                        _, targets = torch.max(labels, 1)
                    else:
                        targets = labels.long()
                    loss = criteria['classification'](logits, targets)
                
                loss.backward()
                optimizer.step()
                
                task_loss += loss.item()
                steps += 1
            
            avg_task_loss = task_loss / max(1, steps)
            epoch_loss += avg_task_loss
    
    training_time = time.time() - start_time
    
    # Evaluation
    model.eval()
    results = {}
    
    with torch.no_grad():
        for task_id, (name, loader) in enumerate(zip(task_names, dataloaders)):
            all_preds = []
            all_labels = []
            
            for images, labels in tqdm(loader, desc=f"{method_name} - Eval {name}"):
                images = images.to(device)
                logits = model(images, task_id)
                
                if name == 'ChestXray':
                    probs = torch.sigmoid(logits)
                else:
                    probs = torch.softmax(logits, dim=1)
                
                all_preds.append(probs.cpu().numpy())
                all_labels.append(labels.numpy())
            
            import numpy as np
            y_pred = np.concatenate(all_preds, axis=0)
            y_true = np.concatenate(all_labels, axis=0)
            
            metrics = calculate_metrics(y_true, y_pred, task_name=name)
            results[name] = metrics
    
    return {
        'method': method_name,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'param_efficiency': param_efficiency,
        'training_time': training_time,
        'results': results
    }

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on {device}")
    
    # Load data
    print("\nLoading datasets...")
    loader_chest = get_chestxray_loader(os.path.join(args.data_root, 'chestxray'), args.batch_size)
    loader_brats = get_brats_loader(os.path.join(args.data_root, 'brats'), args.batch_size)
    loader_ham = get_ham10000_loader(os.path.join(args.data_root, 'ham10000'), args.batch_size)
    
    dataloaders = [loader_chest, loader_brats, loader_ham]
    task_names = ['ChestXray', 'BraTS', 'HAM10000']
    
    comparison_results = []
    
    # 1. Visual Prompt Learning
    if args.run_prompt:
        print("\n" + "="*60)
        print("METHOD 1: Visual Prompt Learning")
        print("="*60)
        model_prompt = VisualPromptViT(num_prompts=args.num_prompts, num_tasks=3).to(device)
        result_prompt = train_and_evaluate(
            model_prompt, dataloaders, task_names, 
            "Visual Prompt Learning", args, device
        )
        comparison_results.append(result_prompt)
    
    # 2. Adapter Layers
    if args.run_adapter:
        print("\n" + "="*60)
        print("METHOD 2: Adapter Layers")
        print("="*60)
        model_adapter = ViTWithAdapters(num_tasks=3).to(device)
        result_adapter = train_and_evaluate(
            model_adapter, dataloaders, task_names,
            "Adapter Layers", args, device
        )
        comparison_results.append(result_adapter)
    
    # 3. Full Fine-tuning (Baseline)
    if args.run_baseline:
        print("\n" + "="*60)
        print("METHOD 3: Full Fine-tuning (Baseline)")
        print("="*60)
        
        # Create a simple baseline model with unfrozen backbone
        class BaselineModel(nn.Module):
            def __init__(self, embed_dim=768, num_classes_per_task=[14, 4, 7]):
                super().__init__()
                # Load ViT but don't freeze it
                self.backbone = FrozenViTBackbone(pretrained=True)
                # Unfreeze all parameters for full fine-tuning
                for param in self.backbone.parameters():
                    param.requires_grad = True
                
                # MultiTaskHeads expects task_configs as list of dicts
                task_configs = [
                    {'name': 'ChestXray', 'num_classes': 14},
                    {'name': 'BraTS', 'num_classes': 4},
                    {'name': 'HAM10000', 'num_classes': 7}
                ]
                self.heads = MultiTaskHeads(embed_dim=embed_dim, task_configs=task_configs)
            
            def forward(self, x, task_id):
                features = self.backbone(x)  # [Batch, 197, 768]
                # Extract CLS token (first token)
                cls_token = features[:, 0]  # [Batch, 768]
                return self.heads(cls_token, task_id)
        
        model_baseline = BaselineModel().to(device)
        result_baseline = train_and_evaluate(
            model_baseline, dataloaders, task_names,
            "Full Fine-tuning", args, device
        )
        comparison_results.append(result_baseline)
    
    # Print comparison table
    print("\n" + "="*80)
    print("COMPARISON RESULTS")
    print("="*80)
    
    for result in comparison_results:
        print(f"\n{result['method']}:")
        print(f"  Trainable Params: {result['trainable_params']:,} ({result['param_efficiency']:.2f}%)")
        print(f"  Training Time: {result['training_time']:.2f}s")
        print(f"  Metrics:")
        for task_name, metrics in result['results'].items():
            print(f"    {task_name}: {metrics}")
    
    # Save results to CSV
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create summary DataFrame
    summary_data = []
    for result in comparison_results:
        for task_name, metrics in result['results'].items():
            summary_data.append({
                'Method': result['method'],
                'Task': task_name,
                'Trainable_Params': result['trainable_params'],
                'Param_Efficiency_%': result['param_efficiency'],
                'Training_Time_s': result['training_time'],
                **metrics
            })
    
    df = pd.DataFrame(summary_data)
    output_path = os.path.join(args.output_dir, 'comparison_results.csv')
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=1, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--num_prompts', type=int, default=10, help='Number of visual prompts')
    parser.add_argument('--data_root', type=str, default='./data', help='Data root directory')
    parser.add_argument('--output_dir', type=str, default='./experiments/results', help='Output directory')
    
    # Method selection
    parser.add_argument('--run_prompt', action='store_true', default=True, help='Run prompt learning')
    parser.add_argument('--run_adapter', action='store_true', default=True, help='Run adapter method')
    parser.add_argument('--run_baseline', action='store_true', default=True, help='Run baseline fine-tuning')
    
    args = parser.parse_args()
    main(args)
