# Public Link to Trained Model Checkpoints

Per CUHK IERG4320/IEMS5726A submission guidelines, trained model files (`.pt`) are **not** included in the Blackboard ZIP archive and are hosted via the public GitHub links below.

## Download Information

- **Public Model Folder**: https://github.com/yujinjie2026/IEMS5726-final_project/tree/main/local_artifacts/models
- **Direct Download URLs** *(ensure the repository is set to **Public** before grading)*:
  - `weights_500.pt` (Recommended main model — `3→16→2→16→3`, `lr=0.005`, `weight_decay=0.001`, `seed=42`, best Epoch `500`, 2024 Val MSE `0.089670`, 2025 Test MSE `0.190980`):
    https://raw.githubusercontent.com/yujinjie2026/IEMS5726-final_project/main/local_artifacts/models/weights_500.pt
  - `weights_100.pt` (100-epoch comparison checkpoint — `3→16→2→16→3`, `lr=0.005`, `weight_decay=0.001`, `seed=42`, best Epoch `78`, 2024 Val MSE `0.108113`, 2025 Test MSE `0.206333`):
    https://raw.githubusercontent.com/yujinjie2026/IEMS5726-final_project/main/local_artifacts/models/weights_100.pt
- **SHA-256 Checksums**:
  - `weights_500.pt`: `a82eec35daaef6691f215e95b7c87564cbde33fc56110922eb124114726f57ce`
  - `weights_100.pt`: `b6d3a859a9c73ed93d6d5a168fcbad798dcc28cb016e004aaaec18d2c9e76196`

## Local Placement & Verification

Download the checkpoint file(s) and place them inside:

```text
local_artifacts/models/
├── weights_100.pt
└── weights_500.pt
```

Inspect safely on CPU using PyTorch:

```python
import torch
ckpt = torch.load("local_artifacts/models/weights_500.pt", map_location="cpu", weights_only=True)
print(list(ckpt.keys()))
# Expected keys: epochs, best_epoch, seed, hidden_dim, architecture, learning_rate,
# weight_decay, batch_size, feature_order, feature_labels_cn, model_state_dict,
# final_model_state_dict, history, scaler_mean, scaler_scale, pca_components,
# pca_mean, pca_explained_variance_ratio, data_sha256, versions
```
