# EG-VMNet: Edge-Guided Vision Mamba Network for Camouflaged Object Detection

**Manya Sinha, Fancy C**
Department of Networking and Communications, School of Computing,
SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India

**Live demo:** https://egvmnet-cod-demo-cg25munnqefjxevaw3du3t.streamlit.app

---

## The problem

Camouflaged object detection (COD) means finding objects that blend into their surroundings, such as a
lizard on tree bark, a moth on leaves, or a fish on the sea floor. The output is a pixel mask of the hidden
object. COD is harder than ordinary segmentation for two reasons:

- **The object looks like its background.** Colour and texture give little evidence locally, so the model
  has to reason over the whole scene to decide what does not belong.
- **Boundaries are faint.** Even when the rough location is found, the exact outline is easy to miss.

Convolutional networks see only a limited neighbourhood at each layer, and transformers handle global
context at a cost that grows quadratically with image size. Mamba, a selective state space model, offers
global context in **linear time**. EG-VMNet explores whether Mamba, combined with explicit boundary
guidance, makes a compact and effective COD model.

## The method

EG-VMNet has three parts:

1. **Hybrid CNN–Mamba encoder.** The first two stages are ConvNeXt-T stages pretrained on ImageNet. They
   capture local texture at strides 4 and 8. The two deeper stages (strides 16 and 32) are visual
   state-space (VSS) blocks. Each block scans the feature map in four directions (left-to-right,
   right-to-left, top-to-bottom, bottom-to-top), so every position receives information from the whole image.
2. **Mamba context fusion (MCF) decoder.** At each decoding level the skip feature is merged with the
   upsampled deeper feature, then mixed by another VSS block. Global reasoning therefore continues up to
   stride 8, which Mamba's linear cost makes affordable.
3. **Edge-guided refinement.** An edge branch combines the fine stride-4 features with the deepest decoder
   features and predicts the object boundary. The predicted edge map gates and enriches the stride-4
   features before the final prediction.

**Training objective:** the mask predictions at all four decoder levels are supervised (deep supervision).
Each uses weighted binary cross-entropy plus weighted IoU, with extra weight on pixels near the boundary.
The edge branch is trained with BCE + Dice against edges derived from the ground-truth masks.

**Size:** 12.2 M parameters.

## Data

Standard COD protocol:

| Split | Images |
|---|---|
| Training: CAMO train + COD10K train | 4,040 |
| Test: CAMO | 250 |
| Test: COD10K | 2,026 |
| Test: NC4K | 4,121 |

## Training setup

- One NVIDIA T4 GPU (Kaggle), using the mamba-ssm selective-scan CUDA kernels
- 40 epochs, batch size 12, about 2.3 minutes per epoch
- AdamW with warm-up and cosine learning-rate decay
- Multi-scale training at 288, 352 and 416 pixels, with horizontal flips and brightness jitter
- Testing at 352 × 352

## Results

| Dataset | $S_\alpha$ ↑ | $E_\phi$ ↑ | $F^w_\beta$ ↑ | MAE ↓ |
|---|---|---|---|---|
| CAMO | 0.756 | 0.791 | 0.637 | 0.102 |
| COD10K | 0.795 | 0.853 | 0.634 | 0.044 |
| NC4K | 0.822 | 0.866 | 0.718 | 0.060 |

**Comparison with eight published methods** (numbers from FSEL, ECCV 2024, same protocol):

- EG-VMNet has a higher structure measure ($S_\alpha$) than SINet (CVPR 2020) on all three datasets.
- It comes within 0.006 of PFNet (CVPR 2021) on COD10K and NC4K.
- More recent methods such as SINet-V2, ZoomNet, FSPNet and HitNet remain ahead. Those methods use
  backbones that are pretrained on ImageNet throughout. In EG-VMNet, the Mamba stages are trained from scratch on
  4,040 images, so pretraining them is the most promising next step.

**Ablation** (each variant trained for 10 epochs, COD10K $S_\alpha$):

| Variant | Parameters | COD10K $S_\alpha$ |
|---|---|---|
| Convolution only (no Mamba) | 7.0 M | 0.723 |
| Without Mamba decoder | 12.0 M | 0.733 |
| Without edge branch | 12.1 M | 0.730 |
| Full EG-VMNet | 12.2 M | 0.722 |

After 10 epochs all variants lie within 0.010 of each other. This short schedule therefore does not show a
measurable gain from the Mamba blocks or the edge branch. A full-length ablation is needed to judge their effect.

**Speed:** 37.6 images per second on a T4 GPU, and about 2 seconds per image on a CPU in the web demo.

**Examples:** `paper/figs/qualitative_COD10K.png` shows six COD10K test images with the ground truth,
the EG-VMNet prediction and the predicted edge map.

## Web demo

A Streamlit web app runs the trained model on any photo:
https://egvmnet-cod-demo-cg25munnqefjxevaw3du3t.streamlit.app

You can upload images or take a photo with the camera. The app highlights the hidden object, shows the
probability and edge maps, and lets you download the mask. It runs on a CPU with a pure-PyTorch implementation
of the selective scan, so no special GPU kernels are needed.

## Future work

- Pretrain the Mamba encoder stages on ImageNet.
- Run the ablation with the full 40-epoch schedule.
- Learn content-adaptive scan orders instead of fixed raster scans.
- Extend the model to camouflaged object detection in video.