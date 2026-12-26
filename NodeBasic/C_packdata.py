
import folder_paths
from ..main_unit import *



class param_preset:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "optional": {
                "CN1_Strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.001, "display": "slider"}),
                "CN2_Strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.001, "display": "slider"}), 
                "CN12_Strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.001, "display": "slider"}),    
                "CN12_SwitchTime": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),  
                "mix1_factor": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "mix2_factor": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "factor": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "display": "slider"}),
                "intA": ("INT", {"default": 1, "min": 0, "max": 9999, "step": 1,"display": "slider"}),
                "intB": ("INT", {"default": 1, "min": 0, "max": 9999, "step": 1,"display": "slider"}),
            }
        }

    RETURN_TYPES = ("DPIPE",)
    RETURN_NAMES = ("Drun",)
    FUNCTION = "data"
    CATEGORY = "Apt_Preset/stack"

    def data(self, CN1_Strength=1.0, CN2_Strength=1.0, CN12_Strength=1.0, CN12_SwitchTime=1.0, mix1_factor=1.0, mix2_factor=1.0, factor=1.0, intA=1, intB=1):
        # 将参数打包成元组，保持与输入参数一致
        Drun = (CN1_Strength, CN2_Strength, CN12_Strength, CN12_SwitchTime, mix1_factor, mix2_factor, factor, intA, intB)
        return (Drun,)


class Unpack_param:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "Drun": ("DPIPE",)
            },
        }

    # 调整返回类型和名称以匹配param_preset中的参数
    RETURN_TYPES = ("FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "INT", "INT")
    RETURN_NAMES = ("CN1_Strength", "CN2_Strength", "CN12_Strength", "CN12_SwitchTime", "mix1_factor", "mix2_factor", "factor", "intA", "intB")

    FUNCTION = "unpack_pipe"
    CATEGORY = "Apt_Preset/stack"

    def unpack_pipe(self, Drun):
        # 解包元组，顺序与打包时保持一致
        CN1_Strength, CN2_Strength, CN12_Strength, CN12_SwitchTime, mix1_factor, mix2_factor, factor, intA, intB = Drun 
        return (CN1_Strength, CN2_Strength, CN12_Strength, CN12_SwitchTime, mix1_factor, mix2_factor, factor, intA, intB)





class Model_Preset:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {
                "ckpt_name": (["None"] + folder_paths.get_filename_list("checkpoints"), {"default": "None"}),
                "unet_name": (["None"] + folder_paths.get_filename_list("unet"), {"default": "None"}),
                "clip_name1": (["None"] + available_clips, {"default": "None"}),
                "clip_name2": (["None"] + available_clips, {"default": "None"}),
                "clip_name3": (["None"] + available_clips, {"default": "None"}),
                "clip_vision": (["None"] + folder_paths.get_filename_list("clip_vision"), {"default": "None"}),
                "control_net_name": (["None"] + folder_paths.get_filename_list("controlnet"), {"default": "None"}),
                "style_model_name": (["None"] + folder_paths.get_filename_list("style_models"), {"default": "None"}),
                "loras_name": (["None"] + folder_paths.get_filename_list("loras"), {"default": "None"}),
            }
        }

    RETURN_TYPES = ("EPIPE",)
    RETURN_NAMES = ("Erun",)
    FUNCTION = "data"
    CATEGORY = "Apt_Preset/stack"

    def data(self, ckpt_name, unet_name, clip_name1, clip_name2, clip_name3, clip_vision, control_net_name, style_model_name, loras_name):
        Erun = {
            "ckpt_name": ckpt_name,
            "unet_name": unet_name,
            "clip_name1": clip_name1,
            "clip_name2": clip_name2,
            "clip_name3": clip_name3,
            "clip_vision": clip_vision,
            "control_net_name": control_net_name,
            "style_model_name": style_model_name,
            "loras_name": loras_name,
        }
        return (Erun,)


class Unpack_Model:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "Erun": ("EPIPE",),
            }
        }

    RETURN_TYPES = (
        folder_paths.get_filename_list("checkpoints"),
        folder_paths.get_filename_list("unet"),
        available_clips,
        available_clips,
        available_clips,
        folder_paths.get_filename_list("clip_vision"),
        folder_paths.get_filename_list("controlnet"),
        folder_paths.get_filename_list("style_models"),
        folder_paths.get_filename_list("loras"),
    )
    RETURN_NAMES = ("ckpt_name", "unet_name", "clip_name1", "clip_name2", "clip_name3", "clip_vision", "control_net_name", "style_model_name", "loras_name")
    FUNCTION = "unpack_pipe"
    CATEGORY = "Apt_Preset/stack"

    def unpack_pipe(self, Erun):
        ckpt_name = Erun["ckpt_name"]
        unet_name = Erun["unet_name"]
        clip_name1 = Erun["clip_name1"]
        clip_name2 = Erun["clip_name2"]
        clip_name3 = Erun["clip_name3"]
        clip_vision = Erun["clip_vision"]
        control_net_name = Erun["control_net_name"]
        style_model_name = Erun["style_model_name"]
        loras_name = Erun["loras_name"]

        return ckpt_name, unet_name, clip_name1, clip_name2, clip_name3, clip_vision, control_net_name, style_model_name, loras_name


class CN_preset1:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {
                "image": ("IMAGE",),
                "control_net": (folder_paths.get_filename_list("controlnet"), {"default": "control_v11p_sd15_canny.pth"}),
                "Float_Strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.001, "round": 0.001}),
                "Float_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001, "round": 0.001}),
                "Float_end": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.001, "round": 0.001}),
            }
        }

    RETURN_TYPES = ("FPIPE1",)
    RETURN_NAMES = ("Frun1",)
    FUNCTION = "data"
    CATEGORY = "Apt_Preset/stack"

    def data(self, control_net, Float_Strength, Float_start, Float_end, image=None):

        Frun1 = {
            "controlnet": control_net,
            "image": image,
            "Float_Strength": Float_Strength,
            "Float_start": Float_start,
            "Float_end": Float_end,
        }
        return (Frun1,)


class Unpack_CN:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"Frun1": ("FPIPE1",)
            },
        }

    RETURN_TYPES = (folder_paths.get_filename_list("controlnet"), "IMAGE", "FLOAT", "FLOAT", "FLOAT",)
    RETURN_NAMES = ("control_net", "image", "Float_Strength", "Float_start", "Float_end", )
    FUNCTION = "unpack_pipe"
    CATEGORY = "Apt_Preset/stack"

    def unpack_pipe(self, Frun1):
        return (Frun1["controlnet"], Frun1["image"], Frun1["Float_Strength"], Frun1["Float_start"], Frun1["Float_end"], )



class photoshop_preset:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
            },
            "optional": {               
                "Canvas": ("IMAGE",),
                "Mask": ("MASK",),
                "Slider": ("FLOAT", {"forceInput": True,"default": 1,}),
                "Seed": ("INT",{"forceInput": True,"default": 1}),
                "pos": ("STRING", {"forceInput": True,"default": "", }),
                "neg": ("STRING",{"forceInput": True,"default": "",} ),
                "W": ("INT",{"forceInput": True,"default": 512,}),
                "H": ("INT",{"forceInput": True,"default": 512,})}
        }

    RETURN_TYPES = ("FPIPE2",)
    RETURN_NAMES = ("ps_pack",)
    FUNCTION = "pspack"
    CATEGORY = "Apt_Preset/stack"

    def pspack(self, Canvas=None, Mask=None, Slider=1, Seed=1, pos="", neg="", W=512, H=512):
        ps_pack = Canvas, Mask, Slider, Seed, pos, neg, W, H
        
        return (ps_pack,)      # 打包与解包，逗号----数据类型



class Unpack_photoshop:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ps_pack": ("FPIPE2",)},
            
            "optional": {}
        }

    RETURN_TYPES = ("FPIPE2", "IMAGE", "MASK", "FLOAT", "INT", "STRING", "STRING", "INT", "INT",)
    RETURN_NAMES = ("ps_pack", "Canvas", "Mask", "Slider", "Seed", "pos", "neg", "W", "H",)
    FUNCTION = "unpack"
    CATEGORY = "Apt_Preset/stack"

    def unpack(self, ps_pack):
        Canvas, Mask, Slider, Seed, pos, neg, W, H = ps_pack
        return (ps_pack, Canvas, Mask, Slider, Seed, pos, neg, W, H)



class pipe_pack:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "PipeAny": ("PipeAny",),
                "any_1": (ANY_TYPE,),
                "any_2": (ANY_TYPE,),
                "any_3": (ANY_TYPE,),
                "any_4": (ANY_TYPE,),
                "any_5": (ANY_TYPE,),
                "any_6": (ANY_TYPE,),
                "any_7": (ANY_TYPE,),
                "any_8": (ANY_TYPE,),
                "any_9": (ANY_TYPE,),
            }
        }

    CATEGORY = "Apt_Preset/stack"
    RETURN_TYPES = ("PipeAny",)
    RETURN_NAMES = ("PipeAny",)
    FUNCTION = "execute"

    def execute(self, PipeAny=None, any_1=None, any_2=None, any_3=None, any_4=None, any_5=None, any_6=None,
                any_7=None, any_8=None, any_9=None):
        any_1_original = None
        any_2_original = None
        any_3_original = None
        any_4_original = None
        any_5_original = None
        any_6_original = None
        any_7_original = None
        any_8_original = None
        any_9_original = None

        if PipeAny != None:
            (any_1_original, any_2_original, any_3_original, any_4_original, any_5_original,
             any_6_original, any_7_original, any_8_original, any_9_original) = PipeAny

        CAnyPipeMod = []

        CAnyPipeMod.append(any_1 if any_1 is not None else any_1_original)
        CAnyPipeMod.append(any_2 if any_2 is not None else any_2_original)
        CAnyPipeMod.append(any_3 if any_3 is not None else any_3_original)
        CAnyPipeMod.append(any_4 if any_4 is not None else any_4_original)
        CAnyPipeMod.append(any_5 if any_5 is not None else any_5_original)
        CAnyPipeMod.append(any_6 if any_6 is not None else any_6_original)
        CAnyPipeMod.append(any_7 if any_7 is not None else any_7_original)
        CAnyPipeMod.append(any_8 if any_8 is not None else any_8_original)
        CAnyPipeMod.append(any_9 if any_9 is not None else any_9_original)

        return (CAnyPipeMod,)


class pipe_unpack:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "PipeAny": ("PipeAny",),
            },
            "optional": {
            }
        }

    CATEGORY = "Apt_Preset/stack"
    RETURN_TYPES = ("PipeAny",) + (ANY_TYPE,) * 9
    RETURN_NAMES = ("PipeAny", "any_1", "any_2", "any_3", "any_4", "any_5", "any_6", "any_7", "any_8", "any_9")
    FUNCTION = "execute"

    def execute(self, PipeAny=None):
        any_1, any_2, any_3, any_4, any_5, any_6, any_7, any_8, any_9 = PipeAny
        return PipeAny, any_1, any_2, any_3, any_4, any_5, any_6, any_7, any_8, any_9


class unpack_box2:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "box2": ("BOX2",),  # 输入打包的 BOX2 数据
            }
        }

    CATEGORY = "Apt_Preset/stack"
    FUNCTION = "unpack"
    RETURN_TYPES = ("INT", "INT", "INT", "INT")
    RETURN_NAMES = ("w", "h", "x", "y")

    def unpack(self, box2):
        w, h, x, y = box2
        return (w, h, x, y)































