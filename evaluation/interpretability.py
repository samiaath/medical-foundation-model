import torch
import numpy as np
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

class MultiTaskModelWrapper(torch.nn.Module):
    """
    Wraps the MultiTask ViT to make it compatible with GradCAM.
    GradCAM expects forward(x), but our model needs forward(x, task_id).
    This wrapper binds the task_id.
    """
    def __init__(self, model, task_id):
        super().__init__()
        self.model = model
        self.task_id = task_id
        
    def forward(self, x):
        return self.model(x, self.task_id)

class InterpretabilityWrapper:
    def __init__(self, model, target_layer_name="norm"):
        """
        model: VisualPromptViT instance
        target_layer_name: The layer to visualize (usually 'norm' or last block for ViT)
        """
        self.model = model
        
        # Target Layer Resolution for ViT (timm style)
        # Often self.model.backbone.model.blocks[-1].norm1 or similar
        # For simplicity in this frozen backbone, we target the final norm layer
        try:
            self.target_layers = [self.model.backbone.model.norm]
        except AttributeError:
             # Fallback if structure is different
            print("Warning: Could not auto-detect target layer. Using backbone.model.blocks[-1]")
            self.target_layers = [self.model.backbone.model.blocks[-1]]

    def get_attention_map(self, input_tensor, task_id, target_category=None):
        """
        Generates GradCAM attention map.
        input_tensor: [1, 3, 224, 224]
        task_id: int (0, 1, 2)
        target_category: int (optional, defaults to max pred)
        """
        # 1. Wrap model with fixed task_id
        wrapped_model = MultiTaskModelWrapper(self.model, task_id)
        
        # 2. Initialize GradCAM with wrapped model
        cam = GradCAM(model=wrapped_model, target_layers=self.target_layers, use_cuda=torch.cuda.is_available())
        
        # 3. Define Targets
        targets = [ClassifierOutputTarget(target_category)] if target_category is not None else None
        
        # 4. Generate Map
        # Note: input_tensor must be normalized properly
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        
        # In this visual prompt setup, we have [CLS, Prompts, Patches].
        # TIMM ViT maps spatial tokens back to grid, BUT with prompts injected, 
        # the reshaping logic inside pytorch_grad_cam might be offset if it assumes standard ViT.
        # However, since we return 'logits', GradCAM computes generic gradients.
        # The key is: reshape_transform might be needed if standard 2D view is broken.
        # For standard ViT use within GradCAM, it usually handles flattening automatically if supported.
        
        return grayscale_cam[0, :]

    def visualize_on_image(self, rgb_img, cam_mask):
        """
        Overlays CAM on image.
        rgb_img: numpy [H, W, 3] float32 (0-1)
        cam_mask: numpy [H, W] float32 (0-1)
        """
        visualization = show_cam_on_image(rgb_img, cam_mask, use_rgb=True)
        return visualization
