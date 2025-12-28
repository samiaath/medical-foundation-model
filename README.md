# Medical Vision Foundation Model with Prompt Learning
## Multi-Task Diagnostic Project (Deep Learning & Computer Vision)
**Date:** November 20, 2025

## 1. Context and Problem
Foundation Models have revolutionized AI. Unlike traditional specialized models, these models (pre-trained on massive data) can adapt to multiple tasks with few examples (few-shot) or even zero-shot. This project addresses the challenge of adapting a **Vision Foundation Model (ViT)** to multiple medical diagnostic tasks simultaneously using **Visual Prompt Learning**.

### Key Challenges
1.  **Few-shot Adaptation**: Multi-domain adaptation with limited data.
2.  **Cross-domain Knowledge**: Transfer between X-rays, MRI, and Dermatology.
3.  **Interpretability**: Clinical explanations via attention maps.
4.  **Efficiency**: Avoiding full fine-tuning (reducing trainable parameters by ~99%).

## 2. Objectives and Contributions
Develop a system capable of handling 3 tasks simultaneously:
1.  **ChestX-ray14**: Lung pathology classification (14 classes).
2.  **BraTS2020**: Brain tumor detection (4 classes/segmentation).
3.  **HAM10000**: Skin lesion classification (7 classes).

### Proposed Architecture: ViT + Visual Prompt Learning
Instead of fine-tuning the entire 384M parameters of ViT-B/16:
-   **Freeze** the backbone (ImageNet-21k pre-trained).
-   **Inject** learnable "Visual Prompts" (10-20 tokens) into the input sequence.
-   **Train** only the prompts and lightweight task-specific heads.

```mermaid
graph TD
    subgraph Input
    Img[Medical Image (224x224)]
    end

    subgraph "Visual Prompt Learning Module"
    P1[Prompt 1: Chest X-ray]
    P2[Prompt 2: Brain MRI]
    P3[Prompt 3: Skin Lesion]
    end

    subgraph "Frozen Backbone"
    ViT[Vision Transformer (ViT-B/16)]
    ViT -.->|Frozen Parameters| ViT
    end

    subgraph "Task Heads"
    H1[Head 1: 14 Classes]
    H2[Head 2: 4 Classes]
    H3[Head 3: 7 Classes]
    end

    Img --> ViT
    P1 --> ViT
    P2 --> ViT
    P3 --> ViT
    ViT --> H1
    ViT --> H2
    ViT --> H3
```

## 3. Implementation Plan (6 Weeks)

| Week | Phase | Tasks & Deliverables |
| :--- | :--- | :--- |
| **1** | **Setup & Data** | • State of the art review<br>• `data/` loaders implementation<br>• Dataset download scripts |
| **2** | **Baseline** | • Implementation of `models/vit_backbone.py`<br>• Linear Probing Baseline<br>• Training loop setup |
| **3** | **Visual Prompts** | • Implementation of `models/visual_prompt.py`<br>• Parameter freezing logic<br>• Architecture verification |
| **4** | **Multi-Task Training** | • `training/train_prompt.py` execution<br>• Multi-task balancing<br>• WandB integration |
| **5** | **Experiments** | • Comparison: Fine-tuning vs Prompt Learning vs Adapters<br>• Generate results graphs |
| **6** | **Interpretability** | • Grad-CAM visualization for Prompts<br>• Final Report & Demo Notebook |

## 4. Project Structure
```
medical-foundation-model/
├── data/                  # Loaders for ChestXray, BraTS, HAM10000
├── models/                # ViT Backbone, VisualPromptModule, TaskHeads
├── training/              # Training loops for different methods
├── evaluation/            # Metrics and Interpretability
├── experiments/           # Comparison scripts
├── notebooks/             # Exploratory and Demo notebooks
└── requirements.txt       # Dependencies
```

## 5. Usage
### Installation
```bash
pip install -r requirements.txt
```bash
pip install -r requirements.txt
```

> **Note**: If you encounter `OSError: [WinError 126] ... c10.dll`, you need to install the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).

### Running Architecture Verification
```bash
python tests/verify_architecture.py
```

### Training (Prompt Learning)

## 6. Detailed Walkthrough
### Step 1: The Input (Data)
We built 3 doors for data to enter: one for X-rays, one for MRIs, one for Skin photos.
*   **Key Files**: `data/chestxray_loader.py`, `brats_loader.py`, `ham10000_loader.py`
*   **Synthetic Data**: `data/synthetic_generator.py` allows generating valid fake data for testing logic.

### Step 2: The Model ("The Brain")
We took a standard AI (ViT) and "froze" it so it doesn't change. We glued small "Prompt" modules onto it.
*   **Assembly**: `models/model_factory.py` forces the backbone and prompts together.
*   **Backbone**: `models/vit_backbone.py` loads the frozen ViT.
*   **Prompts**: `models/visual_prompt.py` contains the learnable parameters.

### Step 3: The Teacher (Training)
We wrote a script that loops through the data, makes the model guess, and corrects *only* the Prompts.
*   **Script**: `training/train_prompt.py`
*   **Logic**: It balances learning across 3 tasks and saves the best model to `checkpoints/`.

### Step 4: Verification (Metrics & Viz)
We added math to calculate how well it's doing and a tool to see what it looks at.
*   **Metrics**: `evaluation/metrics.py` (AUC, Accuracy).
*   **Interpretability**: `evaluation/interpretability.py` (Grad-CAM heatmaps).
