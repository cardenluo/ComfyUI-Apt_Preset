
import sys
import nodes
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROT = {}
#: QuantLinear's products: [on the fp8 tensor cores, weight dequantized], per format
PATHS = {"int8": [0, 0], "fp8": [0, 0]}
FP8_MAX = 448.0
#: the comfy_quant "format" of each of this file's formats
COMFY_FORMAT = {"int8_convrot": "int8_tensorwise", "fp8_scaled": "float8_e4m3fn"}
_IMPL = os.environ.get("KSR_QUANT_IMPL", "auto").strip().lower()
_FORCE_FALLBACK = os.environ.get("KSR_QUANT_FALLBACK", "0") not in ("", "0")


def convrot_matrix(group: int, device, dtype=torch.float32) -> torch.Tensor:
    """the orthonormal [group, group] rotation, validated as an exact Hadamard, cached per (group, device, dtype)"""
    key = (int(group), str(device), dtype)
    if key not in _ROT:
        path = os.path.join(_DIR, f"convrot_hadamard_{int(group)}.npy")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Kandinsky ImageSR: no convrot rotation for groups of {group} ({path})")
        n = int(group)
        signs = np.where(np.unpackbits(np.load(path), axis=1)[:, :n] > 0, 1, -1).astype(np.int64)
        if signs.shape != (n, n) or not (signs @ signs.T == np.eye(n, dtype=np.int64) * n).all():
            raise ValueError(f"Kandinsky ImageSR: {path} is not an exact Hadamard of order {n}; refusing to use it")
        _ROT[key] = torch.from_numpy(signs.astype(np.float32) * np.float32(n ** -0.5)).to(device=device, dtype=dtype)
    return _ROT[key]


def decode_quant(blob) -> dict:
    """a comfy_quant tensor (uint8 bytes of JSON) -> dict"""
    raw = bytes(blob.cpu().numpy().astype(np.uint8).tobytes()) if isinstance(blob, torch.Tensor) else bytes(blob)
    return json.loads(raw.decode("utf-8"))


def encode_quant(desc: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(desc).encode("utf-8")), dtype=torch.uint8)


def descriptor(fmt: str, group: int = 256) -> dict:
    """the comfy_quant descriptor this file's converter writes for a format"""
    if fmt == "int8_convrot":
        return {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": int(group)}
    if fmt == "fp8_scaled":
        return {"format": "float8_e4m3fn"}
    raise ValueError(f"Kandinsky ImageSR: unknown quantized format {fmt!r}")


def _has_scaled_mm(device) -> bool:
    """fp8 tensor cores on an NVIDIA GPU (not under ROCm: its fp8 kernels are untested here)"""
    if device.type != "cuda" or torch.version.hip is not None or _FORCE_FALLBACK or not hasattr(torch, "_scaled_mm"):
        return False
    return torch.cuda.get_device_capability(device) >= (8, 9)              # Ada (RTX 40) and later


class QuantLinear(nn.Module):
    """a Linear whose weight stays int8 (convrot) or fp8 (scaled) in memory; see the module's docstring"""

    def __init__(self, fmt: str, weight: torch.Tensor, scale: torch.Tensor, bias=None, group: int = 0):
        super().__init__()
        if fmt not in COMFY_FORMAT:
            raise ValueError(f"Kandinsky ImageSR: unknown quantized format {fmt!r}")
        self.fmt, self.group = fmt, int(group)
        self.out_features, self.in_features = int(weight.shape[0]), int(weight.shape[1])
        # frozen parameters, not buffers: ComfyUI's model patcher moves a module to the GPU by its parameters
        frozen = lambda t: nn.Parameter(t, requires_grad=False)  # noqa: E731
        if fmt == "int8_convrot":
            if weight.dtype != torch.int8 or self.group <= 0 or self.in_features % self.group:
                raise ValueError("Kandinsky ImageSR: int8_convrot needs an int8 weight whose input width is a whole "
                                 "number of convrot groups")
            self.qweight = frozen(weight.contiguous())
            self.weight_scale = frozen(scale.reshape(-1, 1).float())
        else:
            if weight.dtype != torch.float8_e4m3fn:
                raise ValueError("Kandinsky ImageSR: fp8_scaled needs a float8_e4m3fn weight")
            self.qweight = frozen(weight.contiguous())
            self.weight_scale = frozen(scale.reshape(()).float())
        self.register_parameter("bias", None if bias is None else frozen(bias.clone()))

    def dequant(self, dtype) -> torch.Tensor:
        """the weight in `dtype`, [out, in], as the stored file means it (the rotation undone for int8)"""
        if (self.fmt == "int8_convrot" and dtype == torch.float16 and self.qweight.device.type == "cuda"
                and torch.cuda.get_device_capability(self.qweight.device) >= (7, 0)):
            # (q * s) @ R.T == (q @ R.T) * s, the scale being per output row. Rotating the raw codes keeps
            # the GEMM in fp16 and cuts the eager traffic from 27 to 11 bytes per parameter.
            R = convrot_matrix(self.group, self.qweight.device, torch.float16)
            w = self.qweight.to(torch.float16).reshape(self.out_features, -1, self.group) @ R.T
            return w.reshape(self.out_features, self.in_features) * self.weight_scale.to(torch.float16)
        w = self.qweight.float() * self.weight_scale
        if self.fmt == "int8_convrot":
            R = convrot_matrix(self.group, w.device)
            w = (w.reshape(self.out_features, -1, self.group) @ R.T).reshape(self.out_features, self.in_features)
        return w.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape, cdt = x.shape, x.dtype
        x2 = x.reshape(-1, shape[-1])
        out = None
        if self.fmt == "fp8_scaled" and _has_scaled_mm(x2.device) and x2.shape[0] % 16 == 0 \
                and cdt in (torch.bfloat16, torch.float16):
            out = self._fp8(x2, cdt)
        if out is None:                       # the weight dequantized, the activations as they are
            PATHS["int8" if self.fmt == "int8_convrot" else "fp8"][1] += 1
            out = F.linear(x2, self.dequant(cdt), None if self.bias is None else self.bias.to(cdt))
        return out.reshape(*shape[:-1], self.out_features)

    def _fp8(self, x2, cdt):
        """W8A8 fp8: one dynamic scale for the activations, the product on the fp8 tensor cores with both scales and the
        bias applied inside it"""
        # a power-of-two scale: exact in every float format (the division loses nothing, the scale handed to the product
        # is the one used) and, fp8 being floating point, no worse than the exact max / 448
        amax = torch.linalg.vector_norm(x2, ord=float("inf")).float().clamp_(min=1e-30)
        sx = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
        x8 = torch.div(x2, sx.to(x2.dtype)).to(torch.float8_e4m3fn)      # |x / sx| <= 448: no clamp needed
        try:
            out = torch._scaled_mm(x8, self.qweight.t(), scale_a=sx, scale_b=self.weight_scale,
                                   bias=None if self.bias is None else self.bias.to(cdt), out_dtype=cdt)
        except RuntimeError:
            return None
        PATHS["fp8"][0] += 1
        return out


# ── ComfyUI's own quantized layers ────────────────────────────────────────────────────────────────────────────────────

def comfy_ops(compute_dtype):
    """(ComfyUI's mixed-precision operations class for this compute dtype, the comfy_quant formats it reads), or
    (None, set()) outside ComfyUI, in a ComfyUI without them, or with KSR_QUANT_IMPL=node"""
    if _IMPL == "node":
        return None, set()
    try:
        import comfy.ops
        from comfy.quant_ops import QUANT_ALGOS
    except Exception:                     # noqa: BLE001  (not inside ComfyUI, or a ComfyUI without quantized ops)
        return None, set()
    if not hasattr(comfy.ops, "mixed_precision_ops"):
        return None, set()
    try:
        return comfy.ops.mixed_precision_ops({}, compute_dtype=compute_dtype), set(QUANT_ALGOS)
    except Exception:                     # noqa: BLE001
        return None, set()


def comfy_linear(ops, weight, scale, desc: dict, bias=None):
    """ComfyUI's quantized Linear holding one stored layer (on the CPU, as ComfyUI loads its own models)"""
    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    m = ops.Linear(in_f, out_f, bias=bias is not None)
    sd = {"weight": weight, "weight_scale": scale, "comfy_quant": encode_quant(desc)}
    if bias is not None:
        sd["bias"] = bias
    res = m.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys or getattr(m, "weight", None) is None:
        raise ValueError(f"ComfyUI's Linear did not take the layer (missing {res.missing_keys}, "
                         f"unexpected {res.unexpected_keys})")
    return m


def agrees(module, ref: QuantLinear, device, dtype, tolerance: float = 0.08):
    """(ok, relative error): `module`'s product on a fixed random input against the product with `ref`'s dequantized
    weight, on `device`. The rounding of int8 / fp8 activations costs a few percent; a misread rotation or scale costs
    tens of percent or more. The module is moved back to the CPU afterwards."""
    gen = torch.Generator().manual_seed(20261130)
    x = torch.randn(256, ref.in_features, generator=gen).to(device=device, dtype=dtype)
    try:
        module.to(device)
        with torch.inference_mode():
            y = module(x).float()
            r = F.linear(x.float(), ref.dequant(torch.float32).to(device),
                         None if ref.bias is None else ref.bias.float().to(device))
        err = float((y - r).norm() / r.norm().clamp_min(1e-12))
    finally:
        module.to("cpu")
    return (err == err and err < tolerance), err


def reset_paths() -> None:
    for v in PATHS.values():
        v[0] = v[1] = 0


def path_report() -> str:
    parts = []
    for k, (fast, slow) in PATHS.items():
        if fast or slow:
            parts.append(f"{k}: {fast:,} on the fp8 tensor cores, {slow:,} with the weight dequantized")
    return "; ".join(parts) or "no QuantLinear product ran"


# ── conversion (the release's converter uses these; the node only loads) ─────────────────────────────────────────────

def quantize_int8_convrot(w: torch.Tensor, group: int = 256):
    """a float weight [out, in] -> (int8 [out, in] of W @ R, float32 scale [out, 1]). In float64, where each rotated value
    (a sum of `group` bfloat16 weights times +-1/sqrt(group), a power of two) comes out exact whatever order the BLAS adds
    in: the same bytes on every machine (in float32 the Mac's and an x86 pod's files differed in the last bits)"""
    w = w.double()
    o, i = w.shape
    R = convrot_matrix(group, w.device, torch.float64)
    wr = (w.reshape(o, i // group, group) @ R).reshape(o, i)
    scale = (wr.abs().amax(dim=1, keepdim=True) / 127.0).clamp_(min=1e-12).float()       # stored float32
    return (wr / scale.double()).round_().clamp_(-127, 127).to(torch.int8), scale


def quantize_fp8_scaled(w: torch.Tensor):
    """a float weight -> (float8_e4m3fn weight, float32 scalar scale)"""
    w = w.float()
    scale = (w.abs().amax() / FP8_MAX).clamp_(min=1e-12)
    return (w / scale).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale.reshape(())



import json
import math
import os
import re
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.utils

try:                                    # the quantized layers (int8_convrot, fp8_scaled): a sibling module
    Q = sys.modules[__name__]
except ImportError:                     # imported as a plain module (tests, scripts)
    import quant as Q  # type: ignore

FORMAT = "kandinsky-imagesr-2.0"
#: the reference pipeline's creativity levels 0..8 per factor (level 4 = the default); x1 = native-resolution
#: enhancement, in the release of 28 Nov 2026 (its tables carry the x1 timesteps; earlier files have x2 and x4 only)
CREATIVITY_T = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
DEFAULT_T = {f: v[4] for f, v in CREATIVITY_T.items()}
FACTORS = (1, 2, 4)
TILE = 1024                     # the release is baked for 128 x 128 latents
BAND_PX = 64                    # the blend band in output pixels; a multiple of 8
VAE_SCALE = 0.3611              # FLUX.1's VAE scaling factor; the pipeline applies no shift
EPS32 = float(np.finfo(np.float32).eps)      # torch's RMSNorm(eps=None) on float32
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
#: the release's transformer config, for a whole-transformer file that carries none
RELEASE_CONFIG = {
    "attention_type": "regular", "axes_dims": [32, 48, 48], "baked_latent_size": 128,
    "baked_timesteps": [0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27,
                        0.278, 0.3, 0.312, 0.346, 0.38],
    "ff_dim": 10240, "in_visual_dim": 16, "model_dim": 2560, "num_visual_blocks": 50, "out_visual_dim": 16,
    "patch_size": [1, 2, 2], "time_dim": 512, "visual_cond": False}
_SHARD = re.compile(r"-\d{5}-of-\d{5}\.safetensors$")


def resolve_t(factor: int, creativity: int = 4, baked=None) -> float:
    factor = int(factor)
    if factor not in FACTORS:
        raise ValueError(f"Kandinsky ImageSR: x{factor}; the model works at x1 (enhancement), x2 or x4")
    creativity = int(creativity)
    if not 0 <= creativity <= 8:
        raise ValueError(f"Kandinsky ImageSR: creativity is 0..8, got {creativity}")
    t = CREATIVITY_T[factor][creativity]
    if baked is not None:
        if factor == 1 and not any(abs(t - float(b)) <= 1e-6 for b in baked):
            raise ValueError("Kandinsky ImageSR: this transformer has no x1 timesteps (x1 came with the release of "
                             "28 Nov 2026); upscale x2 or x4, or load a file packaged with x1")
        t_index(t, baked)
    return t


def t_index(value: float, baked) -> int:
    for i, b in enumerate(baked):
        if abs(float(value) - float(b)) <= 1e-6:
            return i
    raise ValueError(f"Kandinsky ImageSR: t = {value:g} is not one of this model's timesteps "
                     f"({', '.join(f'{float(b):g}' for b in baked)})")


# ── the transformer ───────────────────────────────────────────────────────────────────────────────────────────────────

def rope_tables(h2: int, w2: int, axes=(32, 48, 48), max_period: float = 10000.0):
    """cos / sin (1, h2 w2, 1, sum(axes) / 2) float32 of the 3D RoPE for one frame of h2 x w2 tokens (time position 0),
    channel pairs (2i, 2i + 1) rotated by the i-th angle"""
    def freqs(dim):
        return np.exp(np.float32(-math.log(max_period)) * np.arange(dim, dtype=np.float32) / np.float32(dim)).astype(
            np.float32)
    ft, fh, fw = (freqs(a // 2) for a in axes)
    at = np.zeros((h2, w2, ft.size), np.float32)
    ah = np.broadcast_to(np.outer(np.arange(h2, dtype=np.float32), fh)[:, None, :], (h2, w2, fh.size))
    aw = np.broadcast_to(np.outer(np.arange(w2, dtype=np.float32), fw)[None, :, :], (h2, w2, fw.size))
    args = np.concatenate([at, ah, aw], axis=-1).reshape(1, h2 * w2, 1, -1).astype(np.float32)
    return torch.from_numpy(np.cos(args)), torch.from_numpy(np.sin(args))


def _rope(x, cos, sin):
    b, l, h, d = x.shape
    p = x.float().reshape(b, l, h, d // 2, 2)
    x0, x1 = p[..., 0], p[..., 1]
    return torch.stack([cos * x0 - sin * x1, sin * x0 + cos * x1], dim=-1).reshape(b, l, h, d)


def _ln32(x):
    return F.layer_norm(x.float(), (x.shape[-1],), eps=1e-5)


def _rms32(x, w):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS32) * w.float()


class _Weight(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))


class Attention(nn.Module):
    def __init__(self, dim: int, inner: int, head_dim: int):
        super().__init__()
        self.heads, self.head_dim = inner // head_dim, head_dim
        self.to_query, self.to_key, self.to_value = nn.Linear(dim, inner), nn.Linear(dim, inner), nn.Linear(dim, inner)
        self.query_norm, self.key_norm = _Weight(head_dim), _Weight(head_dim)
        self.out_layer = nn.Linear(inner, dim)

    def forward(self, x, cos, sin):
        b, l, _ = x.shape
        cdt = x.dtype
        shape = (b, l, self.heads, self.head_dim)
        q = _rms32(self.to_query(x).view(shape), self.query_norm.weight).to(cdt)
        k = _rms32(self.to_key(x).view(shape), self.key_norm.weight).to(cdt)
        v = self.to_value(x).view(shape)
        q = _rope(q, cos, sin).to(torch.bfloat16).to(cdt)
        k = _rope(k, cos, sin).to(torch.bfloat16).to(cdt)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           scale=self.head_dim ** -0.5)
        return self.out_layer(o.transpose(1, 2).reshape(b, l, -1))


class FeedForward(nn.Module):
    def __init__(self, dim: int, ff: int):
        super().__init__()
        self.in_layer, self.out_layer = nn.Linear(dim, ff, bias=False), nn.Linear(ff, dim, bias=False)

    def forward(self, x):
        return self.out_layer(F.gelu(self.in_layer(x)))           # the exact GELU


class Block(nn.Module):
    """a Kandinsky 5 visual block whose zero-text cross-attention is a per-timestep bias"""

    def __init__(self, dim: int, inner: int, ff: int, head_dim: int, n_t: int):
        super().__init__()
        self.self_attention = Attention(dim, inner, head_dim)
        self.feed_forward = FeedForward(dim, ff)
        self.register_buffer("xattn_bias_table", torch.zeros(n_t, dim))
        #: the modulation for each baked timestep (float32): (shift, scale, gate) x (self-attention, cross-attention,
        #: feed-forward); the cross-attention third is unused (its output is the bias above)
        self.register_buffer("mod_table", torch.zeros(n_t, 9 * dim))

    def forward(self, x, cos, sin, ti, cdt, rdt):
        d = x.shape[-1]
        m = self.mod_table[ti][:, None, :]
        h = (_ln32(x) * (m[..., d:2 * d] + 1.0) + m[..., :d]).to(cdt)
        x = (x.float() + m[..., 2 * d:3 * d] * self.self_attention(h, cos, sin).float()).to(rdt)
        x = (x.float() + self.xattn_bias_table[ti][:, None, :]).to(rdt)
        h = (_ln32(x) * (m[..., 7 * d:8 * d] + 1.0) + m[..., 6 * d:7 * d]).to(cdt)
        return (x.float() + m[..., 8 * d:] * self.feed_forward(h).float()).to(rdt)


class _Embed(nn.Module):
    def __init__(self, n_in: int, dim: int):
        super().__init__()
        self.in_layer = nn.Linear(n_in, dim)


class _Out(nn.Module):
    def __init__(self, dim: int, n_out: int, n_t: int):
        super().__init__()
        self.out_layer = nn.Linear(dim, n_out)
        self.register_buffer("mod_table", torch.zeros(n_t, 2 * dim))     # (shift, scale) per baked timestep


class KandinskySRTransformer(nn.Module):
    """(B, 16, H, W) float32 latent + (B,) timestep indices -> the velocity (B, 16, H, W) float32"""

    def __init__(self, cfg: dict, block_dims, compute_dtype=torch.bfloat16, residual_dtype=None):
        super().__init__()
        check_config(cfg)
        self.cfg = dict(cfg)
        self.dim = int(cfg["model_dim"])
        self.axes = tuple(int(a) for a in cfg["axes_dims"])
        self.channels = int(cfg["in_visual_dim"])
        self.baked = tuple(float(v) for v in cfg["baked_timesteps"])
        self.compute_dtype = compute_dtype
        #: the residual stream: the compute dtype, except float32 under float16 (its range) unless asked otherwise
        self.residual_dtype = residual_dtype if residual_dtype is not None else (
            torch.float32 if compute_dtype == torch.float16 else compute_dtype)
        n_t, hd = len(self.baked), sum(self.axes)
        self.block_dims = [(int(i), int(f)) for i, f in block_dims]
        self.visual_embeddings = _Embed(4 * self.channels, self.dim)
        self.visual_transformer_blocks = nn.ModuleList(
            [Block(self.dim, inner, ff, hd, n_t) for inner, ff in self.block_dims])
        self.out_layer = _Out(self.dim, 4 * int(cfg["out_visual_dim"]), n_t)
        self._rope_cache = {}

    def _rope(self, h2, w2, device):
        key = (h2, w2, str(device))
        if key not in self._rope_cache:
            cos, sin = rope_tables(h2, w2, self.axes)
            self._rope_cache = {key: (cos.to(device), sin.to(device))}
        return self._rope_cache[key]

    def forward(self, lat, ti):
        b, c, h, w = lat.shape
        if h % 2 or w % 2 or c != self.channels:
            raise ValueError(f"Kandinsky ImageSR: a latent of {c}x{h}x{w}; {self.channels} channels and even sides")
        h2, w2 = h // 2, w // 2
        cdt, rdt = self.compute_dtype, self.residual_dtype
        x = lat.permute(0, 2, 3, 1).reshape(b, h2, 2, w2, 2, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h2 * w2, 4 * c)
        x = self.visual_embeddings.in_layer(x.to(cdt)).to(rdt)
        cos, sin = self._rope(h2, w2, lat.device)
        for block in self.visual_transformer_blocks:
            x = block(x, cos, sin, ti, cdt, rdt)
        d = self.dim
        m = self.out_layer.mod_table[ti][:, None, :]
        y = self.out_layer.out_layer((_ln32(x) * (m[..., d:] + 1.0) + m[..., :d]).to(cdt)).float()
        # the 64 outputs of a patch are (channel, row, column)
        return y.reshape(b, h2, w2, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)


def check_config(cfg: dict) -> None:
    if cfg.get("attention_type", "regular") != "regular":
        raise ValueError("Kandinsky ImageSR: only the release's regular attention is supported")
    if cfg.get("visual_cond", False):
        raise ValueError("Kandinsky ImageSR: a visual-conditioning checkpoint is not this release's layout")
    if list(cfg.get("patch_size", (1, 2, 2))) != [1, 2, 2]:
        raise ValueError(f"Kandinsky ImageSR: patch size {cfg.get('patch_size')}; the release has 1 x 2 x 2")
    if not cfg.get("baked_timesteps"):
        raise ValueError("Kandinsky ImageSR: not a baked (zero-text) release: no baked_timesteps in the config")


def expected_shapes(cfg: dict, block_dims) -> dict:
    """every tensor of the release's transformer (name -> shape), at the given per-block widths. A release with
    "baked_visual_modulation" (kandinskylab's since 28 Nov 2026) stores each block's modulation as a per-timestep table
    (visual_modulation_table: shift, scale, gate of the self-attention and of the feed-forward) instead of the layer"""
    d, n_t = int(cfg["model_dim"]), len(cfg["baked_timesteps"])
    baked = bool(cfg.get("baked_visual_modulation"))
    td, hd = int(cfg["time_dim"]), sum(cfg["axes_dims"])
    c_in, c_out = int(cfg["in_visual_dim"]), int(cfg["out_visual_dim"])
    out = {"time_embed_table": (n_t, td), "visual_embeddings.in_layer.weight": (d, 4 * c_in),
           "visual_embeddings.in_layer.bias": (d,), "out_layer.modulation.out_layer.weight": (2 * d, td),
           "out_layer.modulation.out_layer.bias": (2 * d,), "out_layer.out_layer.weight": (4 * c_out, d),
           "out_layer.out_layer.bias": (4 * c_out,)}
    for i, (inner, ff) in enumerate(block_dims):
        p = f"visual_transformer_blocks.{i}."
        if baked:
            out[p + "visual_modulation_table"] = (n_t, 6 * d)
        else:
            out.update({p + "visual_modulation.out_layer.weight": (9 * d, td),
                        p + "visual_modulation.out_layer.bias": (9 * d,)})
        out.update({p + "xattn_bias_table": (n_t, d), p + "feed_forward.in_layer.weight": (ff, d),
                    p + "feed_forward.out_layer.weight": (d, ff), p + "self_attention.query_norm.weight": (hd,),
                    p + "self_attention.key_norm.weight": (hd,), p + "self_attention.out_layer.weight": (d, inner),
                    p + "self_attention.out_layer.bias": (d,)})
        for n in ("to_query", "to_key", "to_value"):
            out[p + f"self_attention.{n}.weight"] = (inner, d)
            out[p + f"self_attention.{n}.bias"] = (inner,)
    return out


# ── reading the weights ───────────────────────────────────────────────────────────────────────────────────────────────

def read_header(path: str):
    """a safetensors file's (tensor name -> {dtype, shape}, metadata) without reading any tensor"""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        if n <= 0 or n > 100_000_000:
            raise ValueError(f"{os.path.basename(path)} is not a safetensors file")
        header = json.loads(fh.read(n))
    meta = header.pop("__metadata__", None) or {}
    return header, meta


#: the tensors a quantized layer stores beside its weight (ComfyUI's conventions)
QUANT_COMPANIONS = ("weight_scale", "comfy_quant", "input_scale")


def quantized_layers(src) -> dict:
    """layer name -> (format, convrot group) for every layer stored int8 (int8_convrot) or fp8 (fp8_scaled), read from
    the weight's dtype and its comfy_quant descriptor"""
    out = {}
    for name, dt in src.dtypes.items():
        if not name.endswith(".weight") or dt not in ("I8", "F8_E4M3"):
            continue
        lay = name[: -len(".weight")]
        if lay + ".weight_scale" not in src.shapes:
            raise ValueError(f"Kandinsky ImageSR: {name} is {dt} without a weight_scale")
        desc = Q.decode_quant(src.get(lay + ".comfy_quant")) if lay + ".comfy_quant" in src.shapes else {}
        if dt == "I8":
            if desc.get("format") != "int8_tensorwise" or not desc.get("convrot"):
                raise ValueError(f"Kandinsky ImageSR: {name}: int8 without the convrot descriptor ({desc or 'none'}); "
                                 f"only int8_convrot (Comfy-Org's int8_tensorwise + convrot) is read")
            out[lay] = ("int8_convrot", int(desc.get("convrot_groupsize", 256)))
        else:
            out[lay] = ("fp8_scaled", 0)
    return out


class _QuantBuilder:
    """the quantized layers of one file: ComfyUI's own Linear (its comfy-kitchen kernels) where the running ComfyUI reads
    the format and the first layer of that format agrees with this node's reading of the stored weight on `device`,
    else the node's QuantLinear. impl: format -> "comfy" | "node"; checks: format -> the check's error (or why not)"""

    def __init__(self, src, quant: dict, compute_dtype, device):
        self.src, self.quant, self.cdt = src, quant, compute_dtype
        self.device = device if device is not None else torch.device("cpu")
        self.ops, self.formats = Q.comfy_ops(compute_dtype) if quant else (None, set())
        self.impl, self.checks = {}, {}

    def __call__(self, lay: str, bias):
        fmt, group = self.quant[lay]
        w, s = self.src.get(lay + ".weight"), self.src.get(lay + ".weight_scale")
        ref = Q.QuantLinear(fmt, w, s, bias=bias, group=group)
        if self.impl.get(fmt) == "node":
            return ref
        if self.ops is None or Q.COMFY_FORMAT[fmt] not in self.formats:
            self.impl[fmt] = "node"
            self.checks.setdefault(fmt, "this ComfyUI has no quantized Linear for it" if self.ops is None
                                   else f"this ComfyUI does not read {Q.COMFY_FORMAT[fmt]}")
            return ref
        desc = (Q.decode_quant(self.src.get(lay + ".comfy_quant")) if lay + ".comfy_quant" in self.src.shapes
                else Q.descriptor(fmt, group))
        try:
            m = Q.comfy_linear(self.ops, w, s, desc, bias)
            if fmt not in self.impl:              # the first layer of a format is checked before any of them is used
                ok, err = Q.agrees(m, ref, self.device, self.cdt)
                self.checks[fmt] = err
                self.impl[fmt] = "comfy" if ok else "node"
        except Exception as e:                    # noqa: BLE001  (a ComfyUI that cannot hold or run the layer)
            self.checks[fmt] = f"{type(e).__name__}: {str(e)[:160]}"
            self.impl[fmt] = "node"
        return m if self.impl[fmt] == "comfy" else ref


def is_transformer_file(path: str) -> bool:
    """a whole Kandinsky ImageSR transformer in one file: our format tag, or (without metadata) the embedding, the time
    table and the output layer together in a file that is not one shard of a split checkpoint"""
    if not path.endswith(".safetensors") or _SHARD.search(path):
        return False
    try:
        header, meta = read_header(path)
    except (OSError, ValueError):
        return False
    if meta.get("format") == FORMAT:
        return True
    return all(k in header for k in ("time_embed_table", "visual_embeddings.in_layer.weight",
                                     "out_layer.out_layer.weight", "visual_transformer_blocks.0.xattn_bias_table"))


def release_transformer_dir(folder: str):
    """the transformer folder of an official release folder (or that transformer folder itself), else None"""
    for d in (os.path.join(folder, "transformer"), folder):
        if os.path.isfile(os.path.join(d, "config.json")) and (
                os.path.isfile(os.path.join(d, "diffusion_pytorch_model.safetensors.index.json"))
                or os.path.isfile(os.path.join(d, "diffusion_pytorch_model.safetensors"))):
            try:
                cfg = json.load(open(os.path.join(d, "config.json")))
            except (OSError, ValueError):
                continue
            if cfg.get("baked_timesteps") and "model_dim" in cfg:
                return d
    return None


class _Tensors:
    """name -> tensor on the CPU, read one at a time from one file or from a release folder's shards"""

    def __init__(self, path: str):
        from safetensors import safe_open
        self.handles, self.where, self.shapes, self.dtypes = {}, {}, {}, {}
        if os.path.isdir(path):
            tdir = release_transformer_dir(path)
            if tdir is None:
                raise FileNotFoundError(f"Kandinsky ImageSR: {path} holds no release transformer (config.json with "
                                        f"its safetensors)")
            self.cfg = json.load(open(os.path.join(tdir, "config.json")))
            index = os.path.join(tdir, "diffusion_pytorch_model.safetensors.index.json")
            files = (sorted(set(json.load(open(index))["weight_map"].values())) if os.path.isfile(index)
                     else ["diffusion_pytorch_model.safetensors"])
            files = [os.path.join(tdir, f) for f in files]
        else:
            _header, meta = read_header(path)
            beside = os.path.join(os.path.dirname(path), "config.json")
            if meta.get("config"):
                self.cfg = json.loads(meta["config"])
            elif os.path.isfile(beside):                          # a release's transformer file, its config beside it
                self.cfg = json.load(open(beside))
            else:
                self.cfg = dict(RELEASE_CONFIG)
            files = [path]
        for f in files:
            header, _ = read_header(f)
            self.handles[f] = safe_open(f, framework="pt", device="cpu")
            for name, info in header.items():
                self.where[name] = f
                self.shapes[name] = tuple(info["shape"])
                self.dtypes[name] = info.get("dtype", "")

    def get(self, name):
        return self.handles[self.where[name]].get_tensor(name)

    def close(self):
        self.handles.clear()


def load_transformer(path: str, precision: str = "bfloat16", check_device=None, residual: str = "float32") -> KandinskySRTransformer:
    """the transformer of a single file or a release folder, on the CPU, its modulation folded into per-timestep tables;
    the linear layers in the compute dtype, norms and tables in float32. A quantized file's layers stay int8 / fp8
    (_QuantBuilder; check_device = where ComfyUI's quantized layers are checked, the device they will run on).
    residual: under float16 precision, "float32" keeps the residual stream in float32 (the reference's numerics),
    "float16" halves its traffic and the casts around it (an experiment: check it on real images before trusting it)"""
    if precision not in DTYPES:
        raise ValueError(f"Kandinsky ImageSR: precision {precision!r}; one of {', '.join(DTYPES)}")
    if residual not in ("float32", "float16"):
        raise ValueError("Kandinsky ImageSR: residual_dtype is float32 or float16")
    wdt = DTYPES[precision]
    rdt = DTYPES[residual] if (wdt == torch.float16 and residual == "float16") else None
    src = _Tensors(path)
    try:
        cfg = src.cfg
        check_config(cfg)
        n, hd, d = int(cfg["num_visual_blocks"]), sum(cfg["axes_dims"]), int(cfg["model_dim"])
        baked = bool(cfg.get("baked_visual_modulation"))
        dims = []
        for i in range(n):
            p = f"visual_transformer_blocks.{i}."
            if p + "self_attention.to_query.weight" not in src.shapes or p + "feed_forward.in_layer.weight" not in src.shapes:
                raise ValueError(f"Kandinsky ImageSR: block {i} is missing from {os.path.basename(path)}")
            inner = src.shapes[p + "self_attention.to_query.weight"][0]
            if inner % hd:
                raise ValueError(f"Kandinsky ImageSR: block {i} has {inner} attention channels, not heads of {hd}")
            dims.append((inner, src.shapes[p + "feed_forward.in_layer.weight"][0]))
        want = expected_shapes(cfg, dims)
        missing = sorted(set(want) - set(src.shapes))
        quant = quantized_layers(src)                # layer -> (format, convrot group), int8_convrot / fp8_scaled
        extra = sorted(k for k in set(src.shapes) - set(want)
                       if not (k.rsplit(".", 1)[0] in quant and k.rsplit(".", 1)[1] in QUANT_COMPANIONS))
        bad = sorted(k for k in want if k in src.shapes and src.shapes[k] != tuple(want[k]))
        if missing or extra or bad:
            raise ValueError(f"Kandinsky ImageSR: {os.path.basename(path)} is not a Kandinsky ImageSR transformer: "
                             f"{len(missing)} tensor(s) missing ({', '.join(missing[:3]) or '-'}), {len(extra)} unexpected "
                             f"({', '.join(extra[:3]) or '-'}), {len(bad)} at another shape ({', '.join(bad[:3]) or '-'})")
        qmods = {}
        qbuild = _QuantBuilder(src, quant, wdt, check_device)
        act = F.silu(src.get("time_embed_table").float())

        def fold(prefix):
            return act @ src.get(prefix + ".weight").float().T + src.get(prefix + ".bias").float()

        sd = {"visual_embeddings.in_layer.weight": src.get("visual_embeddings.in_layer.weight").to(wdt),
              "visual_embeddings.in_layer.bias": src.get("visual_embeddings.in_layer.bias").to(wdt),
              "out_layer.out_layer.weight": src.get("out_layer.out_layer.weight").to(wdt),
              "out_layer.out_layer.bias": src.get("out_layer.out_layer.bias").to(wdt),
              "out_layer.mod_table": fold("out_layer.modulation.out_layer")}
        for i in range(n):
            p = f"visual_transformer_blocks.{i}."
            for name in ("to_query", "to_key", "to_value", "out_layer"):
                lay = p + f"self_attention.{name}"
                if lay in quant:
                    qmods[lay] = qbuild(lay, src.get(lay + ".bias").to(wdt))
                    continue
                for kind in ("weight", "bias"):
                    sd[p + f"self_attention.{name}.{kind}"] = src.get(p + f"self_attention.{name}.{kind}").to(wdt)
            for name in ("query_norm", "key_norm"):
                sd[p + f"self_attention.{name}.weight"] = src.get(p + f"self_attention.{name}.weight").float()
            for name in ("in_layer", "out_layer"):
                lay = p + f"feed_forward.{name}"
                if lay in quant:
                    qmods[lay] = qbuild(lay, None)
                    continue
                sd[p + f"feed_forward.{name}.weight"] = src.get(p + f"feed_forward.{name}.weight").to(wdt)
            sd[p + "xattn_bias_table"] = src.get(p + "xattn_bias_table").float()
            if baked:                       # (n_t, 6 d) -> the (n_t, 9 d) layout: the unused cross-attention third zero
                tab = src.get(p + "visual_modulation_table").float()
                sd[p + "mod_table"] = torch.cat([tab[:, :3 * d], torch.zeros(tab.shape[0], 3 * d), tab[:, 3 * d:]], dim=1)
            else:
                sd[p + "mod_table"] = fold(p + "visual_modulation.out_layer")
    finally:
        src.close()
    with torch.device("meta"):
        model = KandinskySRTransformer(cfg, dims, wdt, residual_dtype=rdt)
    # assign=True: every tensor keeps its own dtype (compute-dtype weights, float32 norms and tables). The float tensors
    # load first and the quantized layers are put in after: a later load_state_dict would empty ComfyUI's quantized Linear
    res = model.load_state_dict({k: v.contiguous() for k, v in sd.items()}, strict=False, assign=True)
    missing = [k for k in res.missing_keys if k.rsplit(".", 1)[0] not in qmods]
    if missing or res.unexpected_keys:
        raise ValueError(f"Kandinsky ImageSR: loading left {len(missing)} tensor(s) missing ({', '.join(missing[:3])}) and "
                         f"{len(res.unexpected_keys)} unexpected ({', '.join(res.unexpected_keys[:3])})")
    for lay, mod in qmods.items():                    # the quantized Linears replace the float ones (int8 / fp8 kept)
        parent, attr = lay.rsplit(".", 1)
        setattr(model.get_submodule(parent), attr, mod)
    model.quantized = {fmt: sum(1 for v in quant.values() if v[0] == fmt) for fmt in {v[0] for v in quant.values()}}
    model.quant_impl, model.quant_checks = dict(qbuild.impl), dict(qbuild.checks)
    return model.eval().requires_grad_(False)


# ── the tiled upscale ─────────────────────────────────────────────────────────────────────────────────────────────────

def tile_positions(length: int, tile: int, stride: int) -> list:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions

#New
def window(height: int, width: int, *, top: bool, bottom: bool, left: bool, right: bool,
           band: int) -> torch.Tensor:
    """Flat-top cosine-skirt window: 1 everywhere except a `band`-px raised-cosine
    feather on each side that faces a neighbouring tile; image-border sides stay flat."""
    def profile(n: int, first: bool, last: bool) -> np.ndarray:
        w = np.ones(n, np.float32)
        b = min(band, n)
        if b > 0:
            ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(b, dtype=np.float32)
                                       / np.float32(max(b - 1, 1)))).astype(np.float32)
            if not first:
                w[:b] = np.minimum(w[:b], ramp)           # 0 -> 1 over the first b px
            if not last:
                w[-b:] = np.minimum(w[-b:], 1.0 - ramp)   # 1 -> 0 over the last b px
        return w
    wy, wx = profile(height, top, bottom), profile(width, left, right)
    return torch.from_numpy(wy[:, None] * wx[None, :])


#New
def plan_tiles(height: int, width: int, factor: int, tile: int = TILE, band_px: int = BAND_PX):
    factor = int(factor)
    if tile <= 0 or tile % factor:
        raise ValueError(f"tile side {tile} must be a positive multiple of {factor}")
    lq = tile // factor
    # explicit band, in OUTPUT pixels
    if not 0 < band_px < tile or band_px % factor:
        raise ValueError("band_px must lie in (0, tile) and be a multiple of factor")
    stride = lq - band_px // factor
    ph, pw = max(height, lq), max(width, lq)
    return lq, (ph, pw), tile_positions(ph, lq, stride), tile_positions(pw, lq, stride)

@torch.no_grad()
def upscale_frames(imgs: torch.Tensor, factor: int, t: float, step, encode, decode, tile: int = TILE,
                   band_px: int = BAND_PX):
    """(N, H, W, 3) float32 0..1 -> (N, f H, f W, 3) float32 0..1 on the CPU, the reference pipeline for a batch.
    encode(px (1, T, T, 3) 0..1) -> z (1, 16, T/8, T/8) float32 in the pipeline's scaling (the posterior mean x 0.3611);
    step(z) -> the velocity, the same shape; decode(z) -> px (1, T, T, 3) 0..1. Reports per-tile progress through ComfyUI's ProgressBar.
    """
    factor = int(factor)

    imgs = imgs.detach().to("cpu", torch.float32)
    n, height, width = int(imgs.shape[0]), int(imgs.shape[1]), int(imgs.shape[2])
    lq, (ph, pw), tops, lefts = plan_tiles(height, width, factor, tile, band_px)

    n_tiles = len(tops) * len(lefts)
    bar = comfy.utils.ProgressBar(n * n_tiles)

    grid = [(top, left) for top in tops for left in lefts]
    outs = []
    for f in range(n):
        x = imgs[f].permute(2, 0, 1)[None]
        if (ph, pw) != (height, width):
            x = F.pad(x, (0, pw - width, 0, ph - height), mode="replicate")      # the edge pixels repeated
        acc = torch.zeros(ph * factor, pw * factor, 3)
        weights = torch.zeros(ph * factor, pw * factor, 1)
        for k, (top, left) in enumerate(grid):
            up = F.interpolate(x[:, :, top:top + lq, left:left + lq], size=(tile, tile), mode="bicubic",
                               align_corners=False).clamp(0.0, 1.0)
            z = encode(up.permute(0, 2, 3, 1).contiguous()).to("cpu", torch.float32)
            v = step(z).to("cpu", torch.float32)
            out = decode(z - float(t) * v).to("cpu", torch.float32)[0].clamp(0.0, 1.0)
            r, c = divmod(k, len(lefts))
            win = window(tile, tile, top=r == 0, bottom=r == len(tops) - 1, left=c == 0,
                         right=c == len(lefts) - 1, band=band_px)[..., None]
            y0, x0 = top * factor, left * factor
            acc[y0:y0 + tile, x0:x0 + tile] += out * win
            weights[y0:y0 + tile, x0:x0 + tile] += win
            bar.update(1)
        outs.append((acc / weights.clamp_min(1e-6))[: height * factor, : width * factor])
    return torch.stack(outs), n_tiles

@torch.no_grad()
def upscale_image(img: torch.Tensor, factor: int, t: float, step, encode, decode, tile: int = TILE,
                  band_px: int = BAND_PX) -> torch.Tensor:
    """one picture through upscale_frames, the single-image entry of this file"""
    out, _ = upscale_frames(img[None], factor, t, step, encode, decode, tile=tile, band_px=band_px)
    return out[0]


"""LVNodes/ComfyUI-Kandinsky-ImageSR: Kandinsky ImageSR 2.0 (kandinskylab's one-step image upscaler) in PyTorch, inside
ComfyUI: the pruned Kandinsky-ImageSR-2.0-Prune-2.7B or the official 4.5B model, x1 (native-resolution enhancement), x2 or x4.

Two nodes. Kandinsky ImageSR Model loads the transformer from models/diffusion_models: a single .safetensors file
(Kandinsky-ImageSR-2.0-Prune-2.7B ships as one) or the official release folder downloaded there. Kandinsky ImageSR Upscale
runs it with FLUX.1's VAE (ae.safetensors from Load VAE): the picture is cut into tiles, each enlarged bicubically to
1024 px, encoded, corrected by one transformer pass and decoded, and the tiles are blended back (ksr_torch.py). The
transformer is handed to ComfyUI's model management like its own upscale models, so it moves to the GPU when it runs and
is unloaded when another model needs the room.
"""
import os
import time

import torch

import comfy.model_management as mm
import comfy.model_patcher
import comfy.utils
import folder_paths

K = sys.modules[__name__]

FOLDER = "diffusion_models"
DEFAULT_FILE = "kandinsky_image_sr_2.0_int8_convrot.safetensors"
KANDINSKY_SR = "KANDINSKY_SR"
CATEGORY = "image/upscaling/Kandinsky ImageSR"
#: what one transformer pass on a 1024 x 1024 tile needs beside its weights: measured on an RTX 2060 with the int8
# file (KSR_TIMING=1: peak allocation 2.54 GiB with 2.10 GiB of weights, so ~0.45 GiB of activations and attention),
# tripled for margin; a bigger number does not buy safety here, it buys a VAE eviction on every step call
STEP_MEMORY = 3 * 1024 ** 3 // 2
#: caps on the VAE's own per-call reservations, for exactly one model tile (ComfyUI's formulas ask 1767 B/px of a
# 1024^2 image for encode = 3.49 GiB and 4.25 GiB for decode - paper demands that on a 6 GB card always exceed what
# is free beside the transformer, so free_memory() evicts the transformer on every VAE call; the tile's real working
# set fits with room to spare, so the node caps the demands during a run and ComfyUI's own OOM-retry covers a
# underestimate on an unusual card)
VAE_MEM_ENCODE = int(1.30 * 1024 ** 3)
VAE_MEM_DECODE = int(1.85 * 1024 ** 3)
_HEADERS = {}        # path -> ((size, mtime), is a transformer file)
_LOADED = {}         # (path, stamp, precision) -> KandinskySRModel; only the last one is kept


def _intermediate_dtype():
    """the dtype ComfyUI passes images between nodes in (a newer ComfyUI's setting); float32 in one without it"""
    f = getattr(mm, "intermediate_dtype", None)
    return f() if callable(f) else torch.float32


def _stamp(path):
    st = os.stat(path)
    return st.st_size, st.st_mtime_ns


def _is_transformer_file(path):
    try:
        stamp = _stamp(path)
    except OSError:
        return False
    hit = _HEADERS.get(path)
    if hit is None or hit[0] != stamp:
        hit = (stamp, K.is_transformer_file(path))
        _HEADERS[path] = hit
    return hit[1]


def _release_folders():
    """official release folders (or their transformer folders) inside models/diffusion_models, as 'name/'"""
    out = []
    for base in folder_paths.get_folder_paths(FOLDER):
        if not os.path.isdir(base):
            continue
        for root, dirs, _files in os.walk(base, followlinks=True):
            depth = os.path.relpath(root, base).count(os.sep)
            dirs[:] = sorted(d for d in dirs if not d.startswith(".")) if depth < 2 else []
            if root == base:
                continue
            if K.release_transformer_dir(root) and os.path.basename(root) != "transformer":
                out.append(os.path.relpath(root, base).replace(os.sep, "/") + "/")
                dirs[:] = []
    return out


def _choices():
    files = [n for n in folder_paths.get_filename_list(FOLDER)
             if n.endswith(".safetensors") and _is_transformer_file(folder_paths.get_full_path(FOLDER, n) or "")]
    names = sorted(set(files)) + sorted(set(_release_folders()))
    return names or [DEFAULT_FILE]


def _resolve(name):
    if name.endswith("/"):
        for base in folder_paths.get_folder_paths(FOLDER):
            path = os.path.join(base, name.rstrip("/"))
            if os.path.isdir(path) and K.release_transformer_dir(path):
                return path
    else:
        path = folder_paths.get_full_path(FOLDER, name)
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError(f"Kandinsky ImageSR: '{name}' is not in ComfyUI/models/{FOLDER}. Put "
                            f"{DEFAULT_FILE} there (or the official Kandinsky-ImageSR-2.0 folder).")


class KandinskySRModel:
    """what Kandinsky ImageSR Model hands to the upscaler: the transformer inside ComfyUI's model patcher"""

    def __init__(self, transformer, name, precision):
        self.transformer = transformer
        self.name, self.precision = name, precision
        self.baked = transformer.baked
        cfg = transformer.cfg
        self.tile = int(cfg.get("baked_latent_size", K.TILE // 8)) * 8
        # the classic patcher: ComfyUI's dynamic VRAM (v0.16 on) cannot stream a model of plain torch layers and copies all
        # of it to the GPU again at every load call, one per tile (twice the time a tile on an RTX 4090; the same pixels).
        # KSR_PATCHER=core gives the transformer to ComfyUI's default patcher instead (to compare)
        if os.environ.get("KSR_PATCHER", "classic") == "core":
            patcher_cls = getattr(comfy.model_patcher, "CoreModelPatcher", comfy.model_patcher.ModelPatcher)
        else:
            patcher_cls = comfy.model_patcher.ModelPatcher
        self.patcher = patcher_cls(transformer, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device())
        heads = sorted({inner // sum(transformer.axes) for inner, _ in transformer.block_dims})
        ffs = sorted({ff for _, ff in transformer.block_dims})
        # a quantized layer's int8 / fp8 weight is a parameter too; its scales are not weights
        n = sum(p.numel() for name, p in transformer.named_parameters() if not name.endswith(".weight_scale"))
        q = getattr(transformer, "quantized", {}) or {}
        impl = getattr(transformer, "quant_impl", {}) or {}
        checks = getattr(transformer, "quant_checks", {}) or {}

        def qdesc(fmt, count):
            chk = checks.get(fmt)
            if impl.get(fmt) == "comfy":
                how = f"ComfyUI's quantized kernels, checked: {chk:.1%} off the stored weights"
            else:
                why = f"{chk:.1%} off in ComfyUI's check" if isinstance(chk, float) else (chk or "")
                how = "this node's own layers" + (f"; {why}" if why else "")
            return f", {fmt} in {count} layers ({how})"
        qtxt = "".join(qdesc(fmt, c) for fmt, c in sorted(q.items()))
        resid = f", residual {str(transformer.residual_dtype).split('.')[-1]}" if transformer.compute_dtype == torch.float16 else ""
        self.summary = (f"{len(transformer.block_dims)} blocks, {'/'.join(map(str, heads))} heads, feed-forward "
                        f"{'/'.join(map(str, ffs))}, {n / 1e9:.2f} B weights in the blocks and layers, {precision}{resid}{qtxt}")


class LVKandinskySRModel:
    CATEGORY = CATEGORY
    RETURN_TYPES = (KANDINSKY_SR,)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    DESCRIPTION = ("Loads Kandinsky ImageSR 2.0's transformer from models/diffusion_models: "
                   "kandinsky_imagesr_2.0_2.7B.safetensors (the pruned 2.7B: 12 of 20 heads and half the feed-forward "
                   "in every block, healed by distillation) or the official release folder (4.5B). The modulation "
                   "layers are folded into per-timestep tables at load.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transformer": (_choices(), {"tooltip": "A Kandinsky ImageSR transformer in ComfyUI/models/"
                                "diffusion_models: kandinsky_imagesr_2.0_2.7B.safetensors, or the official "
                                "kandinskylab/Kandinsky-ImageSR-2.0 folder downloaded there (listed as its folder name)."}),
                "precision": (list(K.DTYPES), {"default": "float16", "tooltip": "bfloat16: the release's own "
                              "precision (recommended). float16: for GPUs without bfloat16; the residual stream stays "
                              "float32. float32: exact but slow and twice the memory."}),
            },
            "optional": {
                "residual_dtype": (["float32", "float16"], {"default": "float32", "tooltip":
                              "Only under float16 precision: the dtype of the residual stream through the 50 blocks. "
                              "float32 is the reference's numerics. Measured on an RTX 2060 with the int8 file: "
                              "float16 changes nothing in speed (the pass is GEMM-bound; 4 alternating pairs, "
                              "noise-level ±4%) and stays within 56 dB PSNR, max 14/255 a pixel, no overflows: "
                              "keep float32 unless a future card makes the stream traffic matter."}),
            },
        }

    def load(self, transformer, precision="bfloat16", residual_dtype="float32"):
        path = _resolve(transformer)
        key = (path, _stamp(path) if os.path.isfile(path) else None, precision, residual_dtype)
        if key not in _LOADED:
            _LOADED.clear()
            model = KandinskySRModel(K.load_transformer(path, precision, check_device=mm.get_torch_device(),
                                                        residual=residual_dtype),
                                     transformer, precision)
            print(f"[Kandinsky ImageSR] {transformer}: {model.summary}", flush=True)
            _LOADED[key] = model
        return (_LOADED[key],)


class LVKandinskySRUpscale:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    DESCRIPTION = ("Enhances an image at its own size (x1) or upscales it x2 or x4 with Kandinsky ImageSR 2.0, one "
                   "transformer pass a tile: the picture "
                   "is cut into tiles, each enlarged to 1024 px, encoded by FLUX.1's VAE, corrected and decoded, and "
                   "the tiles are blended. Deterministic: the same input gives the same output.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (KANDINSKY_SR, {"tooltip": "From Kandinsky ImageSR Model."}),
                "vae": ("VAE", {"tooltip": "FLUX.1's VAE (ae.safetensors, from Load VAE): the model works in its "
                                "latent space. FLUX.2's VAE does not fit."}),
                "image": ("IMAGE",),
                "upscale_by": ("INT", {"default": 2, "min": 1, "max": 4, "step": 1, "tooltip": "1 = enhance at the "
                               "same size (x1: the 2.7B of this release and the official release of 28 Nov 2026 or "
                               "later), 2 or 4 = upscale. 3 is not one of the model's factors."}),
                "creativity": ("INT", {"default": 4, "min": 0, "max": 8, "tooltip": "How much the model redraws (the "
                               "timestep of its pass). 4 = the release's default (t 0.05 at x1, 0.15 at x2, 0.244 at x4). x1: 0.005, "
                               "0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118. x2: 0.07, "
                               "0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30. x4: 0.17, 0.1885, 0.207, 0.2255, "
                               "0.244, 0.278, 0.312, 0.346, 0.38. Lower keeps closer to the input, higher invents more "
                               "detail."}),
            },
            "optional": {
                "band_px": ("INT", {"default": K.BAND_PX, "min": 8, "max": 512, "step": 8, "tooltip":
                            "Width of the blend band between neighbouring tiles, in output pixels (multiples of 8). "
                            "Wider hides tile disagreement better; narrower means fewer tiles and a faster run."}),
            },
        }

    def upscale(self, model, vae, image, upscale_by, creativity, band_px=K.BAND_PX, vae_tile=None):
        # vae_tile is gone: the picture arrives at the VAE in the model's own tiles already (1024 px, exactly what
        # the transformer is baked for) and passes untiled through it - sub-tiling would only triple the VAE's work
        # (ComfyUI's tiler averages three tile scales) while, with the reservation caps below, nothing needs evicting
        # anymore; the keyword stays so older saved workflows still bind positionally
        factor = int(upscale_by)
        band_px = max(8, 8 * round(int(band_px) / 8))
        if factor not in K.FACTORS:
            raise ValueError(f"Kandinsky ImageSR: upscale_by is 1, 2 or 4, got {upscale_by}")
        t = K.resolve_t(factor, creativity, model.baked)
        if int(getattr(vae, "latent_channels", 16)) != 16:
            raise ValueError("Kandinsky ImageSR works in FLUX.1's latent space: load FLUX.1's VAE (ae.safetensors) "
                             f"in Load VAE (this one has {vae.latent_channels} latent channels).")
        alpha = None
        if image.shape[-1] == 4:
            alpha, image = image[..., 3:4], image[..., :3]
        frames, height, width = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])

        patcher = model.patcher
        mm.load_models_gpu([patcher, vae.patcher], memory_required=STEP_MEMORY + VAE_MEM_DECODE,
                           force_full_load=True)   # both resident up front; the capped VAE calls below no longer evict
        ti = torch.tensor([K.t_index(t, model.baked)], dtype=torch.long)

        # residency probe: a line every time the transformer's weights change sides of the PCIe bus. With the VAE
        # reservations capped for the duration of the run it must print exactly one line here (-> cuda:0) and never
        # again until another model of the workflow needs the room; a cuda:0/cpu alternation per tile means some
        # other reservation on this machine still outbids the caps below - raise them, they are conservative
        _seen = {"dev": None}

        def _residency_note():
            dev = str(next(patcher.model.parameters()).device)
            if dev != _seen["dev"]:
                print(f"[Kandinsky ImageSR] transformer weights -> {dev}", flush=True)
                _seen["dev"] = dev

    
        orig_mem = (vae.memory_used_encode, vae.memory_used_decode)
        vae.memory_used_encode = lambda shape, dtype, _o=orig_mem[0]: min(_o(shape, dtype), VAE_MEM_ENCODE)
        vae.memory_used_decode = lambda shape, dtype, _o=orig_mem[1]: min(_o(shape, dtype), VAE_MEM_DECODE)

        def encode(px):
            mm.throw_exception_if_processing_interrupted()
            _residency_note()
            return vae.encode(px).float() * K.VAE_SCALE

        def step(z):
            _residency_note()
            mm.load_models_gpu([patcher], memory_required=STEP_MEMORY, force_full_load=True)   # kept loaded: a no-op
            device = patcher.load_device
            with torch.inference_mode():
                return patcher.model(z.to(device, torch.float32), ti.to(device)).float()

        def decode(z):
            _residency_note()
            return vae.decode(z / K.VAE_SCALE)

        device = patcher.load_device
        cuda = getattr(device, "type", "") == "cuda"
        # KSR_TIMING=1: the time of the VAE's encode, the transformer and the VAE's decode, each synchronized (a little
        # slower overall; off by default)
        timing = cuda and os.environ.get("KSR_TIMING", "0") not in ("", "0")
        spent = {"encode": 0.0, "transformer": 0.0, "decode": 0.0}

        def timed(name, fn):
            if not timing:
                return fn

            def run(x):
                torch.cuda.synchronize(device)
                t1 = time.perf_counter()
                y = fn(x)
                torch.cuda.synchronize(device)
                spent[name] += time.perf_counter() - t1
                return y
            return run

        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        K.Q.reset_paths()
        t0 = time.perf_counter()
        try:
            out, n_tiles = K.upscale_frames(image, factor, t, timed("transformer", step), timed("encode", encode),
                                   timed("decode", decode), tile=model.tile, band_px=band_px)
        finally:
            vae.memory_used_encode, vae.memory_used_decode = orig_mem
        out = out.to(mm.intermediate_device(), _intermediate_dtype())
        if cuda:
            torch.cuda.synchronize(device)
        dt, n = time.perf_counter() - t0, frames * n_tiles
        peak = f", peak {torch.cuda.max_memory_allocated(device) / 1024 ** 3:.2f} GiB allocated" if cuda else ""
        split = ""
        if timing:
            split = " [" + ", ".join(f"{k} {v / max(n, 1):.3f}" for k, v in spent.items()) + \
                    f", the rest {(dt - sum(spent.values())) / max(n, 1):.3f} s a tile]"
        print(f"[Kandinsky ImageSR] {model.name} x{factor} t {t:g}: {width}x{height} -> {out.shape[2]}x{out.shape[1]}, "
              f"{n} tile(s) in {dt:.1f} s ({dt / max(n, 1):.2f} s a tile){peak}{split}", flush=True)
        if "node" in (getattr(model.transformer, "quant_impl", None) or {}).values():  # the node's own layers' paths
            print(f"[Kandinsky ImageSR] {K.Q.path_report()}", flush=True)
        if alpha is not None:
            a = comfy.utils.common_upscale(alpha.movedim(-1, 1).float(), out.shape[2], out.shape[1], "bilinear",
                                           "disabled")
            out = torch.cat((out, a.movedim(1, -1).to(out)), dim=-1)
        return (out,)


NODE_CLASS_MAPPINGS = {"LVKandinskySRModel": LVKandinskySRModel, "LVKandinskySRUpscale": LVKandinskySRUpscale}
NODE_DISPLAY_NAME_MAPPINGS = {"LVKandinskySRModel": "Kandinsky ImageSR Model", "LVKandinskySRUpscale": "Kandinsky ImageSR Upscale"}


class fx_KandinskySR:
    CATEGORY = "Apt_Preset/imgEffect"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    DESCRIPTION = (
        "creativity创意度：数值越高，新增细节越多、与原图差异也越大\n"
        "precision精度；float16省显存，bfloat16较稳定，float32最耗显存\n"
        "residual_dtype残差：仅float16 时生效；float32更稳定，float16可省显存\n"
        "band_px分块：分块拼接的融合宽度；增大可减轻接缝，但会降低速度"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (_choices(),{"default": "kandinsky_image_sr_2.0_int8_convrot.safetensors"}),
                "vae_name": (folder_paths.get_filename_list("vae"),{"default": "ae.safetensors"}),
                "image": ("IMAGE",),
                "upscale_by": ("INT", {"default": 2, "min": 1, "max": 4, "step": 1}),
                "creativity": ("INT", {"default": 4, "min": 0, "max": 8}),
            },
            "optional": {
                "precision": (list(K.DTYPES), {"default": "float16"}),
                "residual_dtype": (["float32", "float16"], {"default": "float32"}),
                "band_px": ("INT", {"default": K.BAND_PX, "min": 8, "max": 512, "step": 8}),
            },
        }

    def upscale(self, unet_name, vae_name, image, upscale_by, creativity, precision="float16", residual_dtype="float32", band_px=K.BAND_PX):
        model = LVKandinskySRModel().load(unet_name, precision, residual_dtype)[0]
        vae = nodes.VAELoader().load_vae(vae_name)[0]
        return LVKandinskySRUpscale().upscale(model, vae, image, upscale_by, creativity, band_px)


NODE_CLASS_MAPPINGS = {"fx_KandinskySR": fx_KandinskySR}
NODE_DISPLAY_NAME_MAPPINGS = {"fx_KandinskySR": "Apt Kandinsky ImageSR"}



