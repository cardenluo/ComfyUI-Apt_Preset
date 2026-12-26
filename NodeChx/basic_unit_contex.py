import hashlib
import math

import comfy.model_management
import comfy.samplers
import comfy.utils
import folder_paths
import node_helpers
import torch
from PIL import Image
from comfy.ldm.ace.music_flash_decoder import AceMusicFlashDecoder
from comfy.patcher_extension import WrappersMP
from comfy_extras.nodes_audio import vae_decode_audio
from comfy_extras.nodes_custom_sampler import BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
from comfy_extras.nodes_lt import LTXVConcatAVLatent, LTXVSeparateAVLatent
from nodes import (
    CheckpointLoaderSimple, CLIPLoader, CLIPTextEncode, DualCLIPLoader,
    UNETLoader, VAEDecode, VAEEncode, VAELoader, common_ksampler,
)

from ..main_unit import CLIP_TYPE, apply_lora_stack, condi_zero_out, load_upscale_model, new_context, pil2tensor, read_ratios, upscale_with_model
from .main_nodes import Data_basic, _apt_cache_evict_tag, _apt_cache_get, _apt_cache_set, _apt_second_pass_positive
from ..NodeBasic.C_AD import (
    _AD_H3_LATENT_TILE_PRESETS,
    _AD_H3_SAMPLE_LATENT_TILE_CHOICES,
    _AD_H3_SAMPLE_LATENT_TILE_PRESETS,
)
from ..NodeBasic.minimaxH3 import _ad_h3_aligned_tile_regions, _ad_h3_bridge_window, _ad_h3_core_halo_window

try:
    from .load_GGUF.nodes import CLIPLoaderGGUF2, DualCLIPLoaderGGUF, UnetLoaderGGUF2
    GGUF_AVAILABLE = True
except (ImportError, RuntimeError):
    CLIPLoaderGGUF2 = None
    DualCLIPLoaderGGUF = None
    UnetLoaderGGUF2 = None
    GGUF_AVAILABLE = False


_UC_NO_LATENT_TILE = _AD_H3_SAMPLE_LATENT_TILE_CHOICES[0]
_UC_TILED_APPLY_MODEL_KEY = "apt_uc_tiled_apply_model"


def _uc_conditioning_is_empty(conditioning):
    if not conditioning:
        return True
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or not item:
            return False
        value = item[0]
        if not torch.is_tensor(value) or value.numel() > 0:
            return False
    return True


def _uc_empty_audio_latent(conditioning, batch_size):
    audio_codes = conditioning[0][1].get("audio_codes") if conditioning else None
    if audio_codes is None:
        raise ValueError("UC_ksampler needs ACE Music Flash conditioning with audio_codes to create the fallback audio latent")
    return {"samples": torch.zeros((batch_size, 128, audio_codes.shape[-1]), dtype=torch.float32), "type": "audio", "sample_rate": 48000}


def _uc_crop_spatial(value, axis, start, end):
    if not torch.is_tensor(value) or value.ndim != 4:
        return value
    if axis == "H":
        return value[:, :, start:end, :].contiguous()
    return value[:, :, :, start:end].contiguous()


def _uc_crop_scaled(value, axis, start, end, full_size):
    if not torch.is_tensor(value) or value.ndim != 4:
        return value
    cond_size = int(value.shape[-2] if axis == "H" else value.shape[-1])
    cond_start = start * cond_size // full_size
    cond_end = (end * cond_size + full_size - 1) // full_size
    return _uc_crop_spatial(value, axis, cond_start, cond_end)


def _uc_restore_alpha(image, alpha):
    if alpha is None:
        return image
    if alpha.shape[1:3] != image.shape[1:3]:
        alpha = comfy.utils.common_upscale(
            alpha.movedim(-1, 1), image.shape[2], image.shape[1], "bilinear", "disabled"
        ).movedim(1, -1)
    alpha = alpha.to(device=image.device, dtype=image.dtype)
    return torch.cat((image[..., :3], alpha), dim=-1)


def _uc_resolve_tile_preset(preset, width, height):
    if preset in _AD_H3_SAMPLE_LATENT_TILE_PRESETS:
        tile_count, overlap_pixels, bridge_seams = _AD_H3_SAMPLE_LATENT_TILE_PRESETS[preset]
    elif preset in _AD_H3_LATENT_TILE_PRESETS:
        tile_count, overlap_pixels = _AD_H3_LATENT_TILE_PRESETS[preset]
        bridge_seams = False
    else:
        raise ValueError(f"UC sampler: unknown tile preset: {preset}")

    if overlap_pixels == "auto":
        long_edge = max(int(width), int(height))
        short_edge = max(1, min(int(width), int(height)))
        aspect = long_edge / short_edge
        if aspect <= 1.35:
            aspect_overlap = 192
        elif aspect < 1.9:
            aspect_overlap = 256
        elif aspect < 2.2:
            aspect_overlap = 288
        else:
            aspect_overlap = 320

        if long_edge <= 1024:
            length_overlap = 192
        elif long_edge <= 1344:
            length_overlap = 256
        elif long_edge <= 1536:
            length_overlap = 288
        else:
            length_overlap = 320
        overlap_pixels = max(aspect_overlap, length_overlap)

    return int(tile_count), int(overlap_pixels), bool(bridge_seams)


class _UCTiledApplyModel:
    def __init__(self, tile_count, overlap_pixels, bridge_seams=False):
        self.tile_count = int(tile_count)
        self.overlap_pixels = int(overlap_pixels)
        self.bridge_seams = bool(bridge_seams)

    def apply_model_wrapper(self, executor, x, t, c_concat=None, c_crossattn=None,
                            control=None, transformer_options={}, **kwargs):
        if not torch.is_tensor(x) or x.ndim != 4:
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

        height, width = int(x.shape[-2]), int(x.shape[-1])
        axis = "H" if height >= width else "W"
        full_size = height if axis == "H" else width
        halo = max(0, int(round(self.overlap_pixels / 8.0)))
        regions = _ad_h3_aligned_tile_regions(full_size, self.tile_count, halo, alignment=4)
        if len(regions) <= 1 or any(start == 0 and end == full_size for start, end, _, _ in regions):
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

        weighted_regions = []
        for start, end, core_start, core_end in regions:
            window = _ad_h3_core_halo_window(start, end, core_start, core_end, x.device)
            weighted_regions.append((start, end, window))
        if self.bridge_seams and len(regions) > 1 and halo > 0:
            context_half = max(2, int(math.ceil((halo * 1.5) / 2.0)) * 2)
            for index in range(len(regions) - 1):
                boundary = int(regions[index][3])
                start = max(0, boundary - context_half)
                end = min(full_size, boundary + context_half)
                if end - start < 2:
                    continue
                window = _ad_h3_bridge_window(start, end, boundary, halo, x.device)
                weighted_regions.append((start, end, window))

        output = torch.zeros_like(x, dtype=torch.float32)
        weight_shape = (1, 1, full_size, 1) if axis == "H" else (1, 1, 1, full_size)
        weights = torch.zeros(weight_shape, dtype=torch.float32, device=x.device)
        tiled_transformer_options = dict(transformer_options or {})
        qwen_cache_options = dict(tiled_transformer_options.get("qwen_image21_cache", {}))
        qwen_cache_options["device"] = "off"
        tiled_transformer_options["qwen_image21_cache"] = qwen_cache_options
        for start, end, window in weighted_regions:
            window = window.view(1, 1, -1, 1) if axis == "H" else window.view(1, 1, 1, -1)
            prediction = executor(
                _uc_crop_spatial(x, axis, start, end), t,
                _uc_crop_scaled(c_concat, axis, start, end, full_size),
                c_crossattn, control, tiled_transformer_options, **kwargs,
            )
            if axis == "H":
                output[:, :, start:end, :] += prediction.float() * window
                weights[:, :, start:end, :] += window
            else:
                output[:, :, :, start:end] += prediction.float() * window
                weights[:, :, :, start:end] += window
        return (output / weights.clamp_min(1e-8)).to(dtype=x.dtype)


def _uc_tiled_model(model, tile_count, overlap_pixels, bridge_seams=False):
    tiled_model = model.clone()
    state = _UCTiledApplyModel(tile_count, overlap_pixels, bridge_seams)
    tiled_model.add_wrapper_with_key(
        WrappersMP.APPLY_MODEL, _UC_TILED_APPLY_MODEL_KEY, state.apply_model_wrapper
    )
    return tiled_model


class UC_edit(Data_basic):
    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        for name in ("positive", "negative", "vae", "clip", "audio_vae"):
            inputs["optional"].pop(name)
        inputs["optional"]["pos"] = ("STRING", {"default": "", "multiline": True})
        inputs["optional"]["neg"] = ("STRING", {"default": "", "multiline": False})
        return inputs

    RETURN_TYPES = ("RUN_CONTEXT", "MODEL", "LATENT", "IMAGE", "MASK")
    RETURN_NAMES = ("context", "model", "latent", "image", "latent_mask")
    CATEGORY = "Apt_Preset/unit_context"
    NAME = "UC_edit"

    def sample(self, context, model=None, latent=None, latent_image=None,
               latent_mask=None, pos="", neg=""):
        if latent_image is not None:
            vae = context.get("vae")
            if vae is None:
                raise ValueError("UC_edit needs VAE in context to encode latent_image")
            latent = VAEEncode().encode(vae, latent_image)[0]
            if latent_mask is not None:
                latent = self.set_latent_mask2(latent, latent_mask)
            context = new_context(context, latent=latent, images=latent_image, mask=latent_mask)
            latent_image = None
        result = super().sample(
            context, model=model, latent=latent, latent_image=latent_image,
            latent_mask=latent_mask,
        )
        output_context, model, output_positive, output_negative, latent, _, clip, image, mask, _ = result
        updates = {}
        if (pos or neg) and clip is None:
            raise ValueError("UC_edit needs CLIP in context to encode text")
        if pos:
            output_positive = CLIPTextEncode().encode(clip, pos)[0]
            updates["pos"] = pos
        if neg:
            output_negative = CLIPTextEncode().encode(clip, neg)[0]
            updates["neg"] = neg
        if updates:
            output_context = new_context(output_context, positive=output_positive, negative=output_negative, **updates)
        return (output_context, model, latent, image, mask)


class UC_create_context:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
            },
            "optional": {
                "latent": ("LATENT",),
                "audio_vae": ("VAE",),
                "collapse_sampling_parameters": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "仅折叠参数，如果后端缺这些参数，则会被采用",
                }),
                "steps": ("INT", {"default": 20, "min": 0, "max": 10000, "tooltip": "0 = None"}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "tooltip": "0 = None"}),
                "sampler": (["None"] + comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (["None"] + comfy.samplers.KSampler.SCHEDULERS, {"default": "normal"}),
            },
        }

    RETURN_TYPES = ("RUN_CONTEXT", "MODEL", "CLIP")
    RETURN_NAMES = ("context", "model", "clip")
    FUNCTION = "sample"
    CATEGORY = "Apt_Preset/unit_context"

    def sample(self, model, latent=None, vae=None, clip=None, audio_vae=None, steps=20, cfg=8.0,
               sampler="euler", scheduler="normal", collapse_sampling_parameters=False):
        del collapse_sampling_parameters
        context = {
            "model": model,
            "latent": latent,
            "vae": vae,
            "clip": clip,
            "audio_vae": audio_vae,
            "steps": None if steps == 0 else int(steps),
            "cfg": None if cfg == 0.0 else float(cfg),
            "sampler": None if sampler == "None" else sampler,
            "scheduler": None if scheduler == "None" else scheduler,
        }
        return (context, model, clip)


class UC_ksampler:
    ratio_sizes, ratio_dict = read_ratios()
    custom_ratio = "自定义宽和高"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "context": ("RUN_CONTEXT",),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xffffffffffffffff,
                }),
                "denoise": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),
                "VAE_Decode": ("BOOLEAN", {"default": True, "tooltip": "关闭后不生成图片和音频，速度提升",},),
                "tile_size": (
                    list(_AD_H3_SAMPLE_LATENT_TILE_CHOICES),
                    {"default": _UC_NO_LATENT_TILE, "tooltip": "图像 latent 分块采样，与 UC_Ksampler_refine 使用相同算法；不改变 VAE 编解码。"},
                ),
                "sample_parameters": ("BOOLEAN", {
                    "default": False,
                    "label_on": "自定义",
                    "label_off": "继承context",
                    "tooltip": "继承context时使用上游参数,自定义时使用下方参数",
                }),
                "steps": ("INT", {
                    "default": 8,
                    "min": 0,
                    "max": 10000,

                }),
                "cfg": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 100.0,

                }),
                "sampler": (["None"] + comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (["None"] + comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),

                "latent_size": ("BOOLEAN", {
                    "default": False,
                    "label_on": "自定义",
                    "label_off": "继承context",
                    "tooltip": "继承context时优先使用上游latent尺寸",
                }),
                "ratio_selected": ([cls.custom_ratio] + cls.ratio_sizes, {"default": cls.custom_ratio}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 300}),
                "width": ("INT", {"default": 1024, "min": 8, "max": 16384}),
                "height": ("INT", {"default": 1024, "min": 8, "max": 16384}),
            },
            "optional": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent": ("LATENT",),
                "latent_image": ("IMAGE",),
                "latent_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("RUN_CONTEXT", "LATENT", "IMAGE", "AUDIO")
    RETURN_NAMES = ("context", "latent", "image", "audio")
    FUNCTION = "sample"
    CATEGORY = "Apt_Preset/unit_context"
    NAME = "UC_ksampler"

    def set_latent_mask2(self, latent, mask):
        if not isinstance(latent, dict) or "samples" not in latent:
            raise ValueError("latent 必须是包含 'samples' 键的字典")
        newlatent = {"samples": latent["samples"].clone()}
        if mask is not None:
            newlatent["noise_mask"] = mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1]))
        return newlatent

    def sample(self, context, seed, denoise, steps, cfg, sampler, scheduler,
               VAE_Decode, model=None, positive=None, negative=None, latent=None,
               latent_image=None, latent_mask=None, sample_parameters=False,
               latent_size=False, ratio_selected="自定义宽和高", batch_size=1,
               width=1024, height=1024, tile_size=_UC_NO_LATENT_TILE):
        model = model if model is not None else context.get("model")
        positive = positive if positive is not None else context.get("positive")
        negative = negative if negative is not None else context.get("negative")
        vae = context.get("vae")
        audio_vae = context.get("audio_vae")
        clip = context.get("clip")

        if sample_parameters is False:
            steps = context.get("steps")
            cfg = context.get("cfg")
            sampler = context.get("sampler")
            scheduler = context.get("scheduler")

        if steps is None or steps <= 0:
            steps = 8
        if cfg is None:
            cfg = 1.0
        if sampler in (None, "None"):
            sampler = "euler"
        if scheduler in (None, "None"):
            scheduler = "simple"

        if _uc_conditioning_is_empty(positive):
            if clip is None:
                raise ValueError("Cannot encode the default positive prompt without CLIP in context")
            positive = CLIPTextEncode().encode(clip, "")[0]
        if _uc_conditioning_is_empty(negative):
            negative = condi_zero_out(positive)[0]

        if latent_image is not None:
            if vae is None:
                raise ValueError("UC_ksampler needs VAE in context to encode latent_image")
            source_latent = latent if latent is not None else context.get("latent")
            latent = VAEEncode().encode(vae, latent_image)[0]
            source_samples = source_latent.get("samples") if isinstance(source_latent, dict) else None
            if getattr(source_samples, "is_nested", False) and len(source_samples.unbind()) > 1:
                _source_video, source_audio = LTXVSeparateAVLatent.execute(source_latent).result
                latent = LTXVConcatAVLatent.execute(latent, source_audio).result[0]
        elif latent is None and latent_size is False:
            latent = context.get("latent")

        if latent is None:
            if vae is None:
                raise ValueError("UC_ksampler needs VAE in context to create the fallback latent")
            if latent_size is False:
                ratio_selected = "None"
                batch_size = 1
                width = 1024
                height = 1024
            if isinstance(vae.first_stage_model, AceMusicFlashDecoder):
                latent = _uc_empty_audio_latent(positive, batch_size)
            else:
                if ratio_selected not in ("None", "customer_WxH", self.custom_ratio):
                    width = self.ratio_dict[ratio_selected]["width"]
                    height = self.ratio_dict[ratio_selected]["height"]
                width = max(int(width / 8) * 8, 64)
                height = max(int(height / 8) * 8, 64)
                black_tensor = pil2tensor(Image.new("RGB", (width, height), color=(0, 0, 0)))
                latent = VAEEncode().encode(vae, black_tensor)[0]
                latent["samples"] = comfy.utils.repeat_to_batch_size(latent["samples"], batch_size)

        if latent_mask is None:
            latent_mask = context.get("mask")
        if latent is not None and latent_mask is not None:
            latent = self.set_latent_mask2(latent, latent_mask)

        sample_model = model
        if tile_size != _UC_NO_LATENT_TILE:
            samples = latent["samples"]
            if not torch.is_tensor(samples) or samples.is_nested or samples.ndim != 4:
                raise ValueError("UC_ksampler: tile_size requires a 4D image latent; disable tiling for video/audio latents")
            tile_count, overlap_pixels, bridge_seams = _uc_resolve_tile_preset(
                tile_size, int(samples.shape[-1]) * 8, int(samples.shape[-2]) * 8
            )
            if tile_count > 1:
                sample_model = _uc_tiled_model(model, tile_count, overlap_pixels, bridge_seams)

        latent = common_ksampler(
            sample_model, seed, steps, cfg, sampler, scheduler,
            positive, negative, latent, denoise=denoise,
        )[0]

        output_image = None
        output_audio = None
        if VAE_Decode:
            if vae is None:
                raise ValueError("UC_ksampler needs VAE in context when VAE_Decode is enabled")
            if isinstance(vae.first_stage_model, AceMusicFlashDecoder):
                output_audio = vae_decode_audio(audio_vae if audio_vae is not None else vae, latent)
            else:
                output_image = VAEDecode().decode(vae, latent)[0]
            if audio_vae is not None and not isinstance(vae.first_stage_model, AceMusicFlashDecoder):
                output_audio = vae_decode_audio(audio_vae, latent)

        output_context = new_context(
            context, model=model, positive=positive, negative=negative,
            latent=latent, mask=latent_mask, steps=steps, cfg=cfg,
            sampler=sampler, scheduler=scheduler,
        )
        output_context["images"] = output_image
        return (output_context, latent, output_image, output_audio)


class UC_ksampler_custom:
    ratio_sizes, ratio_dict = read_ratios()
    custom_ratio = UC_ksampler.custom_ratio

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "context": ("RUN_CONTEXT",),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xffffffffffffffff,
                }),
                "denoise": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),
                "VAE_Decode": ("BOOLEAN", {"default": True, "tooltip": "关闭后不生成图像和音频，速度提升"}),
                "tile_size": (
                    list(_AD_H3_SAMPLE_LATENT_TILE_CHOICES),
                    {"default": _UC_NO_LATENT_TILE, "tooltip": "图像 latent 分块采样；自定义 guider 不支持分块。"},
                ),
                "sample_parameters": ("BOOLEAN", {
                    "default": False,
                    "label_on": "自定义",
                    "label_off": "继承context",
                    "tooltip": "继承context时使用上游采样参数，自定义时使用下方参数",
                }),
                "steps": ("INT", {"default": 8, "min": 0, "max": 10000}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0}),
                "sampler_name": (["None"] + comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (["None"] + comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
                "latent_size": ("BOOLEAN", {
                    "default": False,
                    "label_on": "自定义",
                    "label_off": "继承context",
                    "tooltip": "继承context时优先使用上游 latent 尺寸",
                }),
                "ratio_selected": ([cls.custom_ratio] + cls.ratio_sizes, {"default": cls.custom_ratio}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 300}),
                "width": ("INT", {"default": 512, "min": 8, "max": 16384}),
                "height": ("INT", {"default": 512, "min": 8, "max": 16384}),
            },
            "optional": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "noise": ("NOISE",),
                "guider": ("GUIDER",),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
                "latent": ("LATENT",),
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("RUN_CONTEXT", "LATENT", "LATENT", "IMAGE", "AUDIO")
    RETURN_NAMES = ("context", "latent", "noise_latent", "image", "audio")
    FUNCTION = "sample"
    CATEGORY = "Apt_Preset/unit_context"
    NAME = "UC_ksampler_custom"

    def sample(self, context, seed, denoise, VAE_Decode, tile_size,
               sample_parameters, steps, cfg, sampler_name, scheduler,
               latent_size, ratio_selected, batch_size, width, height,
               model=None, positive=None, negative=None, noise=None, guider=None,
               sampler=None, sigmas=None, latent=None, image=None):
        model = model if model is not None else context.get("model")
        positive = positive if positive is not None else context.get("positive")
        negative = negative if negative is not None else context.get("negative")
        vae = context.get("vae")
        audio_vae = context.get("audio_vae")
        clip = context.get("clip")

        if sample_parameters is False:
            steps = context.get("steps")
            cfg = context.get("cfg")
            sampler_name = context.get("sampler")
            scheduler = context.get("scheduler")

        if steps is None or steps <= 0:
            steps = 8
        if cfg is None:
            cfg = 1.0
        if sampler_name in (None, "None"):
            sampler_name = "euler"
        if scheduler in (None, "None"):
            scheduler = "simple"

        if _uc_conditioning_is_empty(positive):
            if clip is None:
                raise ValueError("Cannot encode the default positive prompt without CLIP in context")
            positive = CLIPTextEncode().encode(clip, "")[0]
        if _uc_conditioning_is_empty(negative):
            if clip is None:
                raise ValueError("Cannot encode the default negative prompt 'blur' without CLIP in context")
            negative = CLIPTextEncode().encode(clip, "blur")[0]

        context_latent = context.get("latent")
        if image is not None:
            if vae is None:
                raise ValueError("UC_ksampler_custom needs VAE in context to encode image")
            latent = VAEEncode().encode(vae, image)[0]
            source_samples = context_latent.get("samples") if isinstance(context_latent, dict) else None
            if getattr(source_samples, "is_nested", False) and len(source_samples.unbind()) > 1:
                _source_video, source_audio = LTXVSeparateAVLatent.execute(context_latent).result
                latent = LTXVConcatAVLatent.execute(latent, source_audio).result[0]
        elif latent is None and latent_size is False:
            latent = context_latent

        if latent is None:
            if vae is None:
                raise ValueError("UC_ksampler_custom needs VAE in context to create the fallback latent")
            if latent_size is False:
                ratio_selected = "None"
                batch_size = 1
                width = 512
                height = 512
            if isinstance(vae.first_stage_model, AceMusicFlashDecoder):
                latent = _uc_empty_audio_latent(positive, batch_size)
            else:
                if ratio_selected not in ("None", "customer_WxH", self.custom_ratio):
                    width = self.ratio_dict[ratio_selected]["width"]
                    height = self.ratio_dict[ratio_selected]["height"]
                width = max(int(width / 8) * 8, 64)
                height = max(int(height / 8) * 8, 64)
                black_tensor = pil2tensor(Image.new("RGB", (width, height), color=(0, 0, 0)))
                latent = VAEEncode().encode(vae, black_tensor)[0]
                latent["samples"] = comfy.utils.repeat_to_batch_size(latent["samples"], batch_size)

        positive = _apt_second_pass_positive(positive, context_latent, latent)

        sample_model = model
        if tile_size != _UC_NO_LATENT_TILE:
            if guider is not None:
                raise ValueError("UC_ksampler_custom cannot combine tile_size with a custom guider")
            samples = latent["samples"]
            if not torch.is_tensor(samples) or samples.is_nested or samples.ndim != 4:
                raise ValueError("UC_ksampler_custom: tile_size requires a 4D image latent; disable tiling for video/audio latents")
            tile_count, overlap_pixels, bridge_seams = _uc_resolve_tile_preset(
                tile_size, int(samples.shape[-1]) * 8, int(samples.shape[-2]) * 8
            )
            if tile_count > 1:
                sample_model = _uc_tiled_model(model, tile_count, overlap_pixels, bridge_seams)

        if sampler is None:
            sampler = KSamplerSelect().get_sampler(sampler_name)[0]
        if noise is None:
            noise = RandomNoise().get_noise(seed)[0]
        if guider is None:
            guider = BasicGuider().get_guider(sample_model, positive)[0]
        if sigmas is None:
            sigmas = BasicScheduler().get_sigmas(sample_model, scheduler, steps, denoise)[0]

        noise_latent, latent = SamplerCustomAdvanced().sample(noise, guider, sampler, sigmas, latent)

        output_image = None
        output_audio = None
        if VAE_Decode:
            if vae is None:
                raise ValueError("UC_ksampler_custom needs VAE in context when VAE_Decode is enabled")
            if isinstance(vae.first_stage_model, AceMusicFlashDecoder):
                output_audio = vae_decode_audio(audio_vae if audio_vae is not None else vae, latent)
            else:
                output_image = VAEDecode().decode(vae, latent)[0]
            if audio_vae is not None and not isinstance(vae.first_stage_model, AceMusicFlashDecoder):
                output_audio = vae_decode_audio(audio_vae, latent)

        output_context = new_context(
            context, model=model, positive=positive, negative=negative,
            latent=latent, steps=steps, cfg=cfg, sampler=sampler_name,
            scheduler=scheduler, images=output_image,
        )
        return (output_context, latent, noise_latent, output_image, output_audio)


class UC_Ksampler_refine:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "context": ("RUN_CONTEXT",),
                "model_name": (folder_paths.get_filename_list("upscale_models"), {"default": "RealESRGAN_x2.pth"}),
                "upscale_output_scale": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.1,
                    "max": 10.0,
                    "step": 0.05,
                    "tooltip": "最终放大倍数 = 模型倍数X系数",
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xffffffffffffffff,
                    "control_after_generate": True,
                }),
                "denoise": ("FLOAT", {
                    "default": 0.3,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),
                "tile_size": (
                    list(_AD_H3_SAMPLE_LATENT_TILE_CHOICES),
                    {"default": _UC_NO_LATENT_TILE, "tooltip": "按分块数量和重叠像素进行 latent 分块采样。"},
                ),
                "sample_parameters": ("BOOLEAN", {
                    "default": False,
                    "label_on": "自定义",
                    "label_off": "继承context",
                    "tooltip": "继承context时使用上游采样参数；自定义时使用下方四项参数",
                }),
            },
            "optional": {
                "image": ("IMAGE",),
                "steps": ("INT", {"default": 8, "min": 0, "max": 10000}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0}),
                "sampler": (["None"] + comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (["None"] + comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
            },
        }

    RETURN_TYPES = ("RUN_CONTEXT", "IMAGE")
    RETURN_NAMES = ("context", "image")
    FUNCTION = "refine"
    CATEGORY = "Apt_Preset/unit_context"
    NAME = "UC_Ksampler_refine"

    def refine(self, context, model_name, upscale_output_scale, seed, denoise, tile_size,
               image=None, steps=8, cfg=1.0, sampler="euler", scheduler="simple",
               sample_parameters=False):
        model = context.get("model")
        vae = context.get("vae")
        clip = context.get("clip")
        positive = context.get("positive")
        negative = context.get("negative")
        latent = context.get("latent")

        missing = [name for name, value in (("model", model), ("vae", vae)) if value is None]
        if missing:
            raise ValueError(f"UC_Ksampler_refine context is missing: {', '.join(missing)}")
        if _uc_conditioning_is_empty(positive):
            if clip is None:
                raise ValueError("UC_Ksampler_refine needs CLIP to encode the default positive prompt")
            positive = CLIPTextEncode().encode(clip, "")[0]
        if _uc_conditioning_is_empty(negative):
            if clip is None:
                raise ValueError("UC_Ksampler_refine needs CLIP to encode the default negative prompt 'blur'")
            negative = CLIPTextEncode().encode(clip, "blur")[0]
        if image is None:
            image = context.get("images")
        if image is None and latent is not None:
            image = VAEDecode().decode(vae, latent)[0]
        if image is None:
            raise ValueError("UC_Ksampler_refine needs an image or latent in context")

        alpha = image[..., 3:4] if image.shape[-1] == 4 else None
        if alpha is not None:
            image = image[..., :3]

        if sample_parameters is False:
            steps = context.get("steps")
            cfg = context.get("cfg")
            sampler = context.get("sampler")
            scheduler = context.get("scheduler")
        if steps is None or steps <= 0:
            steps = 8
        if cfg is None:
            cfg = 1.0
        if sampler in (None, "None"):
            sampler = "euler"
        if scheduler in (None, "None"):
            scheduler = "simple"
        upscale_model = load_upscale_model(model_name)
        image = upscale_with_model(upscale_model, image)
        image_height, image_width = image.shape[1:3]
        target_width = max(8, round(image_width * float(upscale_output_scale) / 8) * 8)
        target_height = max(8, round(image_height * float(upscale_output_scale) / 8) * 8)
        if (target_height, target_width) != (image_height, image_width):
            image = comfy.utils.common_upscale(
                image.movedim(-1, 1), target_width, target_height, "lanczos", "disabled"
            ).movedim(1, -1)
        latent = VAEEncode().encode(vae, image)[0]

        tile_count, overlap_pixels, bridge_seams = _uc_resolve_tile_preset(
            tile_size, target_width, target_height
        )
        sample_model = (
            _uc_tiled_model(model, tile_count, overlap_pixels, bridge_seams)
            if tile_count > 1 else model
        )
        latent = common_ksampler(
            sample_model, int(seed), int(steps), float(cfg), sampler, scheduler,
            positive, negative, latent, denoise=float(denoise),
        )[0]
        output_image = VAEDecode().decode(vae, latent)[0]
        output_image = _uc_restore_alpha(output_image, alpha)
        output_context = new_context(
            context, model=model, positive=positive, negative=negative, latent=latent,
            images=output_image, steps=steps, cfg=cfg, sampler=sampler, scheduler=scheduler,
        )
        return (output_context, output_image)


class UC_load_model:
    CATEGORY = "Apt_Preset/unit_context"
    _apt_cache_tag = "UC_load_model"
    # Keep the active assets alive across executions.  The shared Apt cache is
    # intentionally weak-reference based, so changing only sampling controls
    # can otherwise release the previous node output before this node gets a
    # chance to reuse it and cause an unnecessary model reload.
    _active_cache_key = None
    _active_cache_payload = None
    @classmethod
    def INPUT_TYPES(cls):
        available_ckpt = folder_paths.get_filename_list("checkpoints")
        available_unets = sorted(set(
            folder_paths.get_filename_list("unet")
            + folder_paths.get_filename_list("unet_gguf")
        ))
        available_clips = sorted(set(
            folder_paths.get_filename_list("text_encoders")
            + folder_paths.get_filename_list("clip_gguf")
        ))
        available_vaes = folder_paths.get_filename_list("vae")

        return {
            "optional": {
                "ckpt_name": (["None"] + available_ckpt,),
                "unet_name": (["None"] + available_unets,),
                "unet_Weight_Dtype": (["None", "default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"],),
                "clip_type": (["None"] + CLIP_TYPE,),
                "clip1": (["None"] + available_clips,),
                "clip2": (["None"] + available_clips,),
                "vae": (["None"] + available_vaes,),
                "audio_vae": (["None"] + available_vaes,),
                "collapse_sampling_parameters": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "仅折叠参数，如果后端缺这些参数，则会被采用",
                }),
                "steps": ("INT", {"default": 20, "min": 1, "max": 999999}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.5, "round": 0.01}),
                "sampler": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
                "over_model": ("MODEL",),
                "over_clip": ("CLIP",),
                "lora_stack": ("LORASTACK",),
            },
            "hidden": {"node_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("RUN_CONTEXT", "MODEL", "CLIP")
    RETURN_NAMES = ("context", "model", "clip")
    FUNCTION = "process_settings"
    NAME = "UC_load_model"

    @staticmethod
    def _load_unet(unet_name, weight_dtype):
        if unet_name == "None":
            return None
        if unet_name.endswith(".gguf"):
            if not GGUF_AVAILABLE or UnetLoaderGGUF2 is None:
                raise RuntimeError("GGUF not installed. Please install gguf and protobuf")
            return UnetLoaderGGUF2().load_unet(
                unet_name, dequant_dtype=None, patch_dtype=None,
                patch_on_device=None,
            )[0]
        return UNETLoader().load_unet(unet_name, weight_dtype)[0]

    @staticmethod
    def _load_clip(clip1, clip2, clip_type):
        if clip1 == "None" and clip2 == "None":
            return None
        if clip1 == "None":
            raise ValueError("clip2 requires clip1")
        if clip2 == "None":
            if clip1.endswith(".gguf"):
                if not GGUF_AVAILABLE or CLIPLoaderGGUF2 is None:
                    raise RuntimeError("GGUF not installed. Please install gguf and protobuf")
                return CLIPLoaderGGUF2().load_clip(clip1, clip_type)[0]
            return CLIPLoader().load_clip(clip1, clip_type, "default")[0]
        if clip1.endswith(".gguf"):
            if not GGUF_AVAILABLE or DualCLIPLoaderGGUF is None:
                raise RuntimeError("GGUF not installed. Please install gguf and protobuf")
            return DualCLIPLoaderGGUF().load_clip(clip1, clip2, clip_type)[0]
        return DualCLIPLoader().load_clip(clip1, clip2, clip_type, "default")[0]

    @classmethod
    def _compute_cache_key(cls, ckpt_name, unet_name, weight_dtype, clip_type,
                           clip1, clip2, vae, audio_vae, lora_stack,
                           over_model, over_clip):
        key_data = (
            f"{cls._apt_cache_tag}|{ckpt_name}|{unet_name}|{weight_dtype}|"
            f"{clip_type}|{clip1}|{clip2}|{vae}|{audio_vae}|{lora_stack}|"
            f"{over_model}|{over_clip}"
        )
        return hashlib.md5(key_data.encode()).hexdigest()

    @classmethod
    def _load_assets_cached(cls, ckpt_name, unet_name, weight_dtype, clip_type,
                            clip1, clip2, vae, audio_vae, lora_stack,
                            over_model, over_clip):
        cache_key = cls._compute_cache_key(
            ckpt_name, unet_name, weight_dtype, clip_type, clip1, clip2,
            vae, audio_vae, lora_stack, over_model, over_clip,
        )
        if cls._active_cache_key == cache_key and cls._active_cache_payload is not None:
            return cls._active_cache_payload

        cached = _apt_cache_get(cache_key)
        if cached is not None:
            cls._active_cache_key = cache_key
            cls._active_cache_payload = cached
            return cached

        # A different asset selection replaces the one retained by this loader.
        # Sampling-only inputs are deliberately absent from cache_key.
        cls._active_cache_key = None
        cls._active_cache_payload = None
        _apt_cache_evict_tag(cls._apt_cache_tag, keep_key=cache_key)
        model = over_model
        clip = over_clip
        checkpoint_vae = None
        if model is None and ckpt_name != "None":
            model, checkpoint_clip, checkpoint_vae = CheckpointLoaderSimple().load_checkpoint(ckpt_name)
            if clip is None:
                clip = checkpoint_clip
        elif model is None:
            model = cls._load_unet(unet_name, weight_dtype)

        if over_clip is None and (clip1 != "None" or clip2 != "None"):
            clip = cls._load_clip(clip1, clip2, clip_type)
        if lora_stack is not None:
            model, clip = apply_lora_stack(model, clip, lora_stack)

        vae_obj = checkpoint_vae
        if isinstance(vae, str) and vae != "None":
            vae_obj = VAELoader().load_vae(vae)[0]
        audio_vae_obj = None
        if isinstance(audio_vae, str) and audio_vae != "None":
            audio_vae_obj = VAELoader().load_vae(audio_vae)[0]

        payload = (model, clip, vae_obj, audio_vae_obj)
        _apt_cache_set(cache_key, payload, tag=cls._apt_cache_tag)
        cls._active_cache_key = cache_key
        cls._active_cache_payload = payload
        return payload

    def process_settings(self, node_id=None, steps=20, cfg=8.0,
                         sampler="euler", scheduler="normal",
                         unet_Weight_Dtype="default", clip_type=None,
                         vae=None, audio_vae=None, unet_name=None,
                         ckpt_name=None, clip1=None, clip2=None,
                         over_model=None, over_clip=None, lora_stack=None,
                         collapse_sampling_parameters=False):
        del node_id, collapse_sampling_parameters
        ckpt_name = ckpt_name or "None"
        unet_name = unet_name or "None"
        clip_type = clip_type or "None"
        clip1 = clip1 or "None"
        clip2 = clip2 or "None"
        if ckpt_name != "None" and unet_name != "None":
            raise ValueError("ckpt_name and unet_name cannot be used at the same time")

        model, clip, vae_obj, audio_vae_obj = self._load_assets_cached(
            ckpt_name, unet_name, unet_Weight_Dtype, clip_type,
            clip1, clip2, vae, audio_vae, lora_stack, over_model, over_clip,
        )

        positive = None
        negative = None
        if clip is not None:
            positive = CLIPTextEncode().encode(clip, "a girl")[0]
            negative = CLIPTextEncode().encode(clip, "worst quality, low quality")[0]
            if clip1 != "None" and clip2 != "None":
                positive = node_helpers.conditioning_set_values(positive, {"guidance": 3.5})

        context = new_context(None, **{
            "model": model,
            "positive": positive,
            "negative": negative,
            "vae": vae_obj,
            "audio_vae": audio_vae_obj,
            "clip": clip,
            "steps": steps,
            "cfg": cfg,
            "sampler": sampler,
            "scheduler": scheduler,
            "guidance": 3.5,
            "clip_type": clip_type,
            "clip1": clip1,
            "clip2": clip2,
            "unet_name": unet_name,
            "ckpt_name": ckpt_name,
            "pos": "a girl",
            "neg": "worst quality, low quality",
            "width": 512,
            "height": 512,
            "batch": 1,
        })
        return (context, model, clip)




import collections.abc

class UC_ContextCache:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "context": ("RUN_CONTEXT",),
                "retain_images": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "是否在输出 context 中保留图片；关闭后图片可在没有其他引用时自然回收。",
                }),
                "unload_clip": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "卸载 CLIP 的显存驻留并从输出 context 移除 CLIP；已生成的条件不受影响。",
                }),
            },
        }

    RETURN_TYPES = ("RUN_CONTEXT",)
    RETURN_NAMES = ("context",)
    FUNCTION = "checkpoint"
    CATEGORY = "Apt_Preset/AD"
    CATEGORY = "Apt_Preset/unit_context"

    def checkpoint(self, context, retain_images=False, unload_clip=False):
        if not isinstance(context, collections.abc.Mapping):
            raise ValueError("AD_Ref2_ContextCache needs a RUN_CONTEXT mapping")
        checkpoint_context = dict(context)
        if not retain_images:
            checkpoint_context["images"] = None
        if unload_clip:
            clip = checkpoint_context.get("clip")
            if clip is not None:
                comfy.model_management.unload_model_and_clones(clip.patcher)
            checkpoint_context["clip"] = None
        return (checkpoint_context,)















