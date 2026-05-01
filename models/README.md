# Model Checkpoints

Trained model weights are not stored in this repository due to file size. Use the links below.

## Available Weights

| Model | Description | Link |
|---|---|---|
| `bvit_brain_epoch_80.pth` | Brain BViT — checkpoint at epoch 80 | Kaggle Models |
| `bvit_final_refined.pth` | Brain BViT — boundary-refined (DiceLoss fine-tune) | Kaggle Models |
| `bvit_final_clinical_production.pth` | Brain BViT — final production weights | Kaggle Models |

## Loading a Checkpoint

```python
import torch
from your_model_file import BayesianViTSeg, make_model_bayesian
from monai.networks.nets import ViT

# Rebuild architecture
model_base = ViT(
    in_channels=4,
    img_size=(96, 96, 96),
    patch_size=(16, 16, 16),
    hidden_size=768,
    mlp_dim=3072,
    num_layers=6,
    num_heads=8,
    pos_embed_type="learnable",
    classification=False
)
model_base = make_model_bayesian(model_base)
model = BayesianViTSeg(model_base)

# Load weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load("bvit_final_clinical_production.pth", map_location=device))
model.to(device)
model.eval()
```
