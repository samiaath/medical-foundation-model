import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import argparse
from tqdm import tqdm
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Project Imports
from models.model_factory import VisualPromptViT
from data.chestxray_loader import get_chestxray_loader
from data.brats_loader import get_brats_loader
from data.ham10000_loader import get_ham10000_loader
from evaluation.metrics import calculate_metrics

# Optional WandB
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

def train_one_epoch(model, dataloaders, task_names, optimizer, criteria, device, epoch):
    model.train()
    total_loss = 0.0
    
    # We iterate through tasks sequentially for simplicity in this implementation
    # A more advanced version would sample batches from all tasks randomly
    
    for task_id, (name, loader) in enumerate(zip(task_names, dataloaders)):
        print(f"  Training Task {task_id+1}/{len(task_names)}: {name}")
        task_loss = 0.0
        steps = 0
        
        for images, labels in tqdm(loader, desc=f"Epoch {epoch} - {name}"):
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward
            logits = model(images, task_id)
            
            # Loss
            if name == 'ChestXray':
                # Multi-label BCE
                loss = criteria['multi_label'](logits, labels.float())
            else:
                # Multi-class CrossEntropy (BraTS/HAM)
                # Labels expected as indices for CrossEntropy
                if len(labels.shape) > 1 and labels.shape[1] > 1:
                     # If one-hot, convert to indices
                     _, targets = torch.max(labels, 1)
                else:
                    targets = labels.long()
                    
                loss = criteria['classification'](logits, targets)
            
            loss.backward()
            optimizer.step()
            
            task_loss += loss.item()
            steps += 1
        
        avg_task_loss = task_loss / max(1, steps)
        total_loss += avg_task_loss
        print(f"    Avg Loss ({name}): {avg_task_loss:.4f}")
        
        if HAS_WANDB:
            wandb.log({f"train_loss_{name}": avg_task_loss, "epoch": epoch})
            
    return total_loss / len(task_names)

def validate(model, dataloaders, task_names, device, epoch):
    model.eval()
    results = {}
    
    with torch.no_grad():
        for task_id, (name, loader) in enumerate(zip(task_names, dataloaders)):
            print(f"  Validating {name}...")
            all_preds = []
            all_labels = []
            
            for images, labels in tqdm(loader, desc=f"Val {epoch} - {name}"):
                images = images.to(device)
                logits = model(images, task_id)
                
                # Convert to probability/numpy for metrics
                if name == 'ChestXray':
                    probs = torch.sigmoid(logits)
                else:
                    probs = torch.softmax(logits, dim=1)
                
                all_preds.append(probs.cpu().numpy())
                all_labels.append(labels.numpy())
                
            y_pred = np.concatenate(all_preds, axis=0)
            y_true = np.concatenate(all_labels, axis=0)
            
            # Calculate task-specific metrics
            metrics = calculate_metrics(y_true, y_pred, task_name=name)
            results[name] = metrics
            
            print(f"    {name} Metrics: {metrics}")
            if HAS_WANDB:
                wandb_metrics = {f"val_{name}_{k}": v for k, v in metrics.items()}
                wandb.log(wandb_metrics)
                
    return results

def train_prompt_learning(args):
    # 1. Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on {device}")
    
    if HAS_WANDB and not args.no_wandb:
        wandb.init(project="medical-foundation-model", name="visual_prompt_run")
        
    os.makedirs(args.save_dir, exist_ok=True)

    # 2. Model
    print("Initializing VisualPromptViT...")
    model = VisualPromptViT(num_prompts=args.num_prompts, num_tasks=3).to(device)
    
    # Optimizer (Prompts + Heads only)
    trainable_params = list(model.prompt_learner.parameters()) + list(model.heads.parameters())
    optimizer = optim.AdamW(trainable_params, lr=args.lr)
    
    criteria = {
        'multi_label': nn.BCEWithLogitsLoss(),
        'classification': nn.CrossEntropyLoss()
    }
    
    # 3. Data
    # Use synthetic if flag is set, otherwise assumes standard paths
    print(f"Loading datasets from {args.data_root}...")
    loader_chest = get_chestxray_loader(os.path.join(args.data_root, 'chestxray'), args.batch_size)
    loader_brats = get_brats_loader(os.path.join(args.data_root, 'brats'), args.batch_size)
    loader_ham = get_ham10000_loader(os.path.join(args.data_root, 'ham10000'), args.batch_size)
    
    dataloaders = [loader_chest, loader_brats, loader_ham]
    task_names = ['ChestXray', 'BraTS', 'HAM10000']

    # 4. Loop
    for epoch in range(args.epochs):
        print(f"\n=== Epoch {epoch+1}/{args.epochs} ===")
        
        # Train
        train_loss = train_one_epoch(model, dataloaders, task_names, optimizer, criteria, device, epoch)
        print(f"Epoch Train Loss: {train_loss:.4f}")
        
        # Validation
        if (epoch + 1) % args.val_interval == 0:
            validate(model, dataloaders, task_names, device, epoch)
            
            # Checkpoint
            torch.save(model.state_dict(), os.path.join(args.save_dir, f"model_epoch_{epoch+1}.pth"))
            print(f"Model saved to {args.save_dir}")

    # Save Final
    torch.save(model.state_dict(), os.path.join(args.save_dir, "visual_prompt_final.pth"))
    print("Training Complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--num_prompts', type=int, default=10)
    parser.add_argument('--data_root', type=str, default='./data')
    parser.add_argument('--save_dir', type=str, default='./checkpoints')
    parser.add_argument('--val_interval', type=int, default=1)
    parser.add_argument('--no_wandb', action='store_true')
    
    args = parser.parse_args()
    train_prompt_learning(args)
