# Architecture Details

## BayesianLinear Layer

Standard `nn.Linear` replaced with a Bayesian linear layer using the **local reparameterization trick**:

- Weights parameterized as `μ` (mean) and `ρ` (log-variance proxy)
- During forward: `w = μ + softplus(ρ) * ε` where `ε ~ N(0,1)`
- KL divergence computed against unit Gaussian prior
- `rho` initialized to `-3.0` → small initial variance for stable early training

```
weight ~ N(weight_mu, softplus(weight_rho)²)
bias   ~ N(bias_mu,   softplus(bias_rho)²)
```

## BayesianViTSeg

Wraps MONAI's `ViT` backbone and adds a segmentation head:

```
Input [B, C, 96, 96, 96]
    → ViT backbone → token sequence [B, 216, 768]  (216 = 6×6×6 patches)
    → remove class token if present (index 0)
    → reshape to [B, 768, 6, 6, 6]
    → trilinear upsample to [B, 768, 96, 96, 96]
    → Conv3d(768 → num_classes, kernel=1)
Output [B, num_classes, 96, 96, 96]
```

## DIoU Loss (3D)

Standard IoU loss augmented with a **centroid distance penalty**:

```
DIoU = 1 - IoU + (d²_centroid / d²_enclosing)
```

This penalizes spatial misalignment even when IoU is acceptable — particularly useful for small structures like the pancreas.

## Training Strategy

### Phase 1 — Initial Training
- Loss: `DiceCELoss` (Dice + Cross-Entropy)
- Optimizer: `AdamW`, lr=`1e-4`, weight_decay=`1e-5`
- Gradient clipping: `max_norm=1.0`

### Phase 2 — Boundary Refinement
- Loss: `DiceLoss` only (better boundary precision)
- Optimizer: `AdamW`, lr=`5e-6`
- Gradient clipping: `max_norm=0.5`
- Epochs: 5

### Phase 3 — Final Polish
- Loss: `DiceLoss(squared_pred=True)` (heavier boundary penalty)
- Optimizer: `AdamW`, lr=`1e-6`
- Gradient clipping: `max_norm=0.5`
- Epochs: 5

## Bayesian Inference

At inference time, run `n=10` stochastic forward passes and aggregate:

```python
def get_bayesian_predictions(model, x, n_samples=10):
    model.train()  # Keep dropout/sampling active
    preds = torch.stack([torch.sigmoid(model(x)) for _ in range(n_samples)])
    mean_pred = preds.mean(dim=0)
    uncertainty = preds.std(dim=0)
    return mean_pred, uncertainty
```

High `uncertainty` values highlight regions where the model is less confident — useful for flagging cases that need radiologist review.
