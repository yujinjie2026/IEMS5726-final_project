# Public Link to Trained Model Checkpoints

Per CUHK IERG4320/IEMS5726A submission guidelines, trained model files (`.pt`) are **not** included in the Blackboard ZIP archive and are hosted via a public download link below.

## Download Information

- **Public Download URL**: `TODO_PUBLIC_MODEL_URL`  
  *(Replace `TODO_PUBLIC_MODEL_URL` with your public GitHub Release, Google Drive "Anyone with the link", or Hugging Face URL before final ZIP packaging.)*
- **Expected Checkpoint Files**:
  - `weights_500.pt` (Recommended / Best validation MSE at Epoch 183: `0.165367156`; also contains `final_model_state_dict` at Epoch 500, `scaler`, PCA baseline parameters, and full training history)
  - `weights_100.pt` (100-epoch baseline reproduction, seed `42`)
- **SHA-256 Checksums**:
  - `weights_500.pt`: `TODO_SHA256`
  - `weights_100.pt`: `TODO_SHA256`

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
print(ckpt.keys())
# Expected keys: model_state_dict (best validation epoch 183), final_model_state_dict, scaler, PCA params, history
```
