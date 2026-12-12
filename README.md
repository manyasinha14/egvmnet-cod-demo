# EG-VMNet: Camouflaged Object Detection demo

A Streamlit web app for EG-VMNet, a vision Mamba network for camouflaged object detection.
Upload your own photos, or take one with the camera. For each photo the app shows:
- the detected object, highlighted on the photo;
- the probability map and the predicted edge map;
- download buttons for the mask and the highlighted image.

It runs on a normal CPU. The Mamba selective scan is implemented in plain PyTorch, so the
mamba-ssm CUDA kernels are not needed. One image takes about 2 seconds.

## 1. Get the model weights (once)

1. On Kaggle, open the training notebook version (the 40-epoch run) and go to **Output**.
2. Download `egvmnet_full/last.pth` (about 145 MB).
3. Shrink it to the weights only (about 23 MB):

   ```
   python export_weights.py path/to/last.pth
   ```

   This creates `weights/egvmnet_fp16.pth`. Do not upload `last.pth` itself; it is too large for GitHub.
   (Some browsers save it as `last.zip`; the script accepts that name too.)

   **Already done:** `weights/egvmnet_fp16.pth` holds the trained 40-epoch model.

## 2. Run on your laptop (optional)

```
pip install -r requirements.txt
streamlit run app.py
```

## 3. Deploy for free on Streamlit Community Cloud

1. **GitHub:** create a new **public** repository, for example `egvmnet-cod-demo`.
   Click *uploading an existing file*, then drag in everything from this folder:
   `app.py`, `egvmnet.py`, `export_weights.py`, `requirements.txt`, `README.md`, and the `weights` and `.streamlit` folders.
   Then click **Commit changes**.
2. **Streamlit:** go to https://share.streamlit.io, sign in with GitHub, and click **Create app**.
   Choose *Deploy a public app from GitHub* and fill in:
   - Repository: `your-name/egvmnet-cod-demo`
   - Branch: `main`
   - Main file path: `app.py`
   - Under **Advanced settings**, Python version: **3.12**
3. Click **Deploy**. The first build takes about 5 minutes. You get a link like
   `https://egvmnet-cod-demo.streamlit.app` that anyone can open.

The weights can also live outside the repository. Upload `egvmnet_fp16.pth` anywhere that has a
direct download link, then add it under the app's **Settings → Secrets** as:
```
WEIGHTS_URL = "https://..."
```

## Why not Vercel?

Vercel runs Python as serverless functions with a 250 MB size limit. PyTorch alone is larger than
that, and Vercel has no long-running model server. Streamlit Community Cloud (or Hugging Face Spaces)
runs the model directly.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `egvmnet.py` | EG-VMNet model (same layers and weight names as the Kaggle notebook) |
| `export_weights.py` | Turns the Kaggle `last.pth` into `weights/egvmnet_fp16.pth` |
| `requirements.txt` | CPU-only PyTorch, timm, Streamlit |
