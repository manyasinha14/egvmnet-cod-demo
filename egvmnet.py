"""EG-VMNet for inference on CPU (or GPU) without the mamba-ssm CUDA kernels.

Same architecture and parameter names as the Kaggle notebook, so the trained weights load directly.
The selective scan runs as a chunked parallel scan in plain PyTorch.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

IMG_SIZE = 352
ENC_DIMS, ENC_DEPTHS, DEC_DIM = (256, 384), (4, 2), 64
D_STATE, EXPAND = 16, 2
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---- selective state-space (Mamba) layer -------------------------------------------------------
def selective_scan_chunked(dA, dBu, Cm, chunk=16):
    # h_t = a_t * h_{t-1} + b_t ; y_t = <h_t, C_t>.  dA, dBu: (B, L, D, N); Cm: (B, L, N)
    B, L, D, N = dA.shape
    T = min(chunk, L); pad = (-L) % T
    if pad:
        dA = F.pad(dA, (0, 0, 0, 0, 0, pad), value=1.0); dBu = F.pad(dBu, (0, 0, 0, 0, 0, pad))
        Cm = F.pad(Cm, (0, 0, 0, pad))
    nC = dA.shape[1] // T
    a, b = dA.view(B, nC, T, D, N), dBu.view(B, nC, T, D, N)
    k = 1
    while k < T:
        b = torch.cat([b[:, :, :k], a[:, :, k:] * b[:, :, :-k] + b[:, :, k:]], dim=2)
        a = torch.cat([a[:, :, :k], a[:, :, k:] * a[:, :, :-k]], dim=2)
        k *= 2
    C = Cm.view(B, nC, T, 1, N)
    h0 = dBu.new_zeros(B, 1, D, N); ys = []
    for c in range(nC):
        hc = b[:, c] + a[:, c] * h0
        ys.append((hc * C[:, c]).sum(-1))
        h0 = hc[:, -1:]
    return torch.cat(ys, dim=1)[:, :L]


class Mamba1D(nn.Module):
    # Pure-PyTorch Mamba block with the same parameters as mamba_ssm.Mamba.
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_inner, self.d_state = expand * d_model, d_state
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, padding=d_conv - 1, groups=self.d_inner)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        L = x.shape[1]
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(self.conv1d(u.transpose(1, 2))[..., :L].transpose(1, 2))
        A = -torch.exp(self.A_log)
        dt, Bm, Cm = torch.split(self.x_proj(u), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        dA = torch.exp(dt.unsqueeze(-1) * A)
        dBu = (dt * u).unsqueeze(-1) * Bm.unsqueeze(2)
        y = selective_scan_chunked(dA, dBu, Cm) + u * self.D
        return self.out_proj(y * F.silu(z))


# ---- building blocks ---------------------------------------------------------------------------
class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout, k=3):
        super().__init__(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class VSSBlock(nn.Module):
    # 4-direction cross-scan (rows / columns, forward / backward) + conv FFN.
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.scan_h = Mamba1D(dim, D_STATE, 4, EXPAND)
        self.scan_v = Mamba1D(dim, D_STATE, 4, EXPAND)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = nn.Sequential(nn.Conv2d(dim, dim * 2, 1), nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2),
                                 nn.GELU(), nn.Conv2d(dim * 2, dim, 1))

    @staticmethod
    def _bi(m, s):
        f, b = m(torch.cat([s, s.flip(1)], dim=0)).chunk(2, dim=0)
        return f + b.flip(1)

    def forward(self, x):
        B, C, H, W = x.shape
        t = self.norm1(x.float().permute(0, 2, 3, 1))
        yh = self._bi(self.scan_h, t.reshape(B, H * W, C)).reshape(B, H, W, C)
        yv = self._bi(self.scan_v, t.transpose(1, 2).reshape(B, H * W, C)).reshape(B, W, H, C).transpose(1, 2)
        x = x + ((yh + yv) * 0.25).permute(0, 3, 1, 2)
        return x + self.ffn(self.norm2(x))


class HybridMambaEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        import timm
        self.pretrained = True
        self.stem = timm.create_model("convnext_tiny", pretrained=False, features_only=True, out_indices=(0, 1))
        d3, d4 = ENC_DIMS
        n3, n4 = ENC_DEPTHS
        self.down3 = nn.Sequential(LayerNorm2d(192), nn.Conv2d(192, d3, 2, 2))
        self.stage3 = nn.Sequential(*[VSSBlock(d3) for _ in range(n3)])
        self.down4 = nn.Sequential(LayerNorm2d(d3), nn.Conv2d(d3, d4, 2, 2))
        self.stage4 = nn.Sequential(*[VSSBlock(d4) for _ in range(n4)])
        self.out_channels = [96, 192, d3, d4]

    def forward(self, x):
        f1, f2 = self.stem(x)
        f3 = self.stage3(self.down3(f2))
        f4 = self.stage4(self.down4(f3))
        return f1, f2, f3, f4


class MCF(nn.Module):
    def __init__(self, dim, has_deep=True):
        super().__init__()
        self.fuse = ConvBNReLU(dim * 2, dim) if has_deep else None
        self.mix = VSSBlock(dim)

    def forward(self, skip, deep=None):
        if deep is not None:
            deep = F.interpolate(deep, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            skip = self.fuse(torch.cat([skip, deep], dim=1))
        return self.mix(skip)


class EGVMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = HybridMambaEncoder()
        c, C = self.encoder.out_channels, DEC_DIM
        self.reduce = nn.ModuleList([ConvBNReLU(ci, C, 1) for ci in c])
        self.mcf4, self.mcf3, self.mcf2 = MCF(C, False), MCF(C), MCF(C)
        self.edge_feat = nn.Sequential(ConvBNReLU(C * 2, C), ConvBNReLU(C, C))
        self.edge_head = nn.Conv2d(C, 1, 1)
        self.fuse1 = ConvBNReLU(C * 2, C)
        self.refine = nn.Sequential(ConvBNReLU(C, C), ConvBNReLU(C, C))
        self.heads = nn.ModuleList([nn.Conv2d(C, 1, 1) for _ in range(4)])

    def forward(self, x):
        size = x.shape[-2:]
        r1, r2, r3, r4 = [m(f) for m, f in zip(self.reduce, self.encoder(x))]
        d4 = self.mcf4(r4)
        d3 = self.mcf3(r3, d4)
        d2 = self.mcf2(r2, d3)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.fuse1(torch.cat([r1, up(d2, r1)], dim=1))
        e = self.edge_feat(torch.cat([r1, up(d4, r1)], dim=1))
        edge = self.edge_head(e)
        d1 = self.refine(d1 + d1 * torch.sigmoid(edge) + e)
        pred = F.interpolate(self.heads[0](d1), size=size, mode="bilinear", align_corners=False)
        edge = F.interpolate(edge, size=size, mode="bilinear", align_corners=False)
        return pred, edge


# ---- loading and prediction --------------------------------------------------------------------
def load_model(path, device="cpu"):
    """Loads weights saved by export_weights.py (or a raw Kaggle last.pth)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck) if isinstance(ck, dict) else ck
    sd = {k: v.float() if torch.is_floating_point(v) else v for k, v in sd.items()}
    model = EGVMNet()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    unexpected = [k for k in unexpected if not k.startswith("heads.")]   # unused deep-supervision heads are fine
    if missing or unexpected:
        raise RuntimeError(f"weights do not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return model.to(device).eval()


@torch.no_grad()
def predict(model, img, size=IMG_SIZE, flip_tta=False, device="cpu"):
    """img: PIL RGB. Returns (probability map, edge map) as float32 arrays in [0, 1] at the image size."""
    w, h = img.size
    x = (np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0 - MEAN) / STD
    x = torch.from_numpy(x).permute(2, 0, 1)[None].to(device)
    if flip_tta:
        x = torch.cat([x, x.flip(-1)], dim=0)
    pred, edge = model(x)
    if flip_tta:
        pred = (pred[:1] + pred[1:].flip(-1)) / 2
        edge = (edge[:1] + edge[1:].flip(-1)) / 2
    up = lambda t: torch.sigmoid(F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False))[0, 0]
    return up(pred).cpu().numpy(), up(edge).cpu().numpy()
