# EG-VMNet: Camouflaged Object Detection with Vision Mamba

**Try it:** https://egvmnet-cod-demo-cg25munnqefjxevaw3du3t.streamlit.app

Upload a photo of an animal or object that blends into its background, or take one with your camera.
EG-VMNet finds the hidden object and shows:
- the object highlighted on the photo, with its outline;
- the probability map and the predicted edge map;
- download buttons for the mask and the highlighted image.

The detection threshold, highlight colour and opacity can be changed in the sidebar.

## The model

EG-VMNet (Edge-Guided Vision Mamba Network) has three parts:
- **Hybrid CNN–Mamba encoder:** ImageNet-pretrained ConvNeXt-T stages capture local texture, and visual state-space (Mamba) blocks with four-direction selective scans add global context in the deep stages.
- **Mamba context fusion (MCF) decoder:** applies a global selective scan at every decoding level.
- **Edge-guided refinement:** an edge branch predicts the object boundary and uses it to sharpen the final mask.

It has 12.2 M parameters. Trained on the standard COD training set (CAMO + COD10K, 4,040 images) for 40 epochs:

| Dataset | $S_\alpha$ ↑ | $E_\phi$ ↑ | $F^w_\beta$ ↑ | MAE ↓ |
|---|---|---|---|---|
| CAMO | 0.756 | 0.791 | 0.637 | 0.102 |
| COD10K | 0.795 | 0.853 | 0.634 | 0.044 |
| NC4K | 0.822 | 0.866 | 0.718 | 0.060 |

The app runs on a CPU. The Mamba selective scan is implemented in plain PyTorch, so the mamba-ssm CUDA kernels are not needed, and one image takes about 2 seconds.

**Authors:** Manya Sinha, Fancy C. Department of Networking and Communications, School of Computing,
SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India.

## Run it on your computer

```
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `egvmnet.py` | EG-VMNet model for inference (same layers and weight names as the training notebook) |
| `egvmnet_fp16.pth` | Trained weights, half precision (23 MB); the app finds it in any folder of the repository |
| `export_weights.py` | Turns a full training checkpoint (`last.pth`) into the small weights file |
| `requirements.txt` | CPU-only PyTorch, timm, Streamlit |

## Deployment

Hosted for free on [Streamlit Community Cloud](https://share.streamlit.io): **Create app** → this repository, branch `main`, main file `app.py`, Python 3.12.
Each new commit to the repository updates the site automatically.
If the weights are kept outside the repository, set `WEIGHTS_URL = "https://..."` under the app's **Settings → Secrets**.
