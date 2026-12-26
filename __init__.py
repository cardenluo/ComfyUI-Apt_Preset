WEB_DIRECTORY = "./web"


__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY", ]

import sys; print(sys.executable)





from .NodeChx.main_nodes import *
from .NodeChx.basic_unit_contex import *
from .NodeChx.main_stack import *
from .NodeChx.IPAdapterPlus import *
from .NodeChx.video_node import *
from .NodeChx.Ksampler_all import *
from .NodeChx.Scheduler import *
from .NodeChx.output_shate import InputShareNode



from .NodeBasic.highway import Data_Highway
from .NodeBasic.C_packdata import *
from .NodeBasic.C_math import *
from .NodeBasic.C_color import *
from .NodeBasic.C_model import *
from .NodeBasic.C_mask import *
from .NodeBasic.C_latent import *
from .NodeBasic.C_viewIO import *
from .NodeBasic.C_viewReferenceSize import IO_Media_Size
from .NodeBasic.View_video_compare import View_image_compare, View_video_compare
from .NodeBasic.View_video_combine import View_video_combine
from .NodeBasic.C_AD import *
from .NodeBasic.AD_scail2_control import AD_scail2_generate, AD_scail2_generate_refine
from .NodeBasic.C_image import *
from .NodeBasic.C_promp import *
from .NodeBasic.C_imgEffect import *
from .NodeBasic.C_imgEffect import Image_effect_Load

from .NodeBasic.C_type import *
from .NodeExcel.ExcelOP import *
from .NodeExcel.text_roles_template import text_Prompt_library
from .NodeExcel.AIagent import *
from .NodeExcel.AI_Qwen_skill import AI_Qwen_skill
from .NodeExcel.doubao_web_node import *

from .NodeBasic.C_flow import *
from .NodeBasic.mask_RMBG import *
from .NodeBasic.mulPreview import *
from .NodeBasic.C_textEffect import *
from .NodeBasic.lay_mul_image import *
from .NodeBasic.set_location import *

from .NodeBasic.mask_human import *
from .NodeChx.sum_text_yaml import *
from .NodeChx.edit_imge import*
from .NodeChx.Qwen_Image2 import sum_QwenImage2, sum_qwenImage21, sum_text_clip_Generate, sum_Ref_Mul_Latent, sum_H3ImageEdit
from .NodeChx.execution_time import ExecutionTime
from .NodeChx.KandinskySR.KandinskySR import fx_KandinskySR

from .NodeBasic.minimaxH3 import *
from .NodeBasic.selflift_h3 import AD_selfliftH3_Sampler







from .NodeBasic.C_test import *



#-load------------------------------------------#



NODE_CLASS_MAPPINGS= {



#-------------------------------------------------------N

"UC_load_model": UC_load_model,
"UC_edit": UC_edit,
"UC_ksampler": UC_ksampler,
"UC_ksampler_custom": UC_ksampler_custom,
"UC_Ksampler_refine": UC_Ksampler_refine,
"UC_create_context": UC_create_context, 
"UC_ContextCache": UC_ContextCache,   
#-------------------------------------------------------S

"Apt_clear_cache": Apt_clear_cache,
"sum_load_adv": sum_load_adv,   
"sum_load_simple": sum_load_simple,

"sum_load_MiniMaxH3": sum_load_MiniMaxH3,

"sum_Ksampler": sum_Ksampler,   #    CATEGORY = "Apt_Preset/chx_ksample/ksample"
"sum_editor": sum_editor,                      
"sum_create_chx": sum_create_chx,  
"sum_latent": sum_latent,       #      CATEGORY = "Apt_Preset/chx_load/😺backup" 
"Data_preset_save": Data_preset_save, #    CATEGORY = "Apt_Preset/chx_load/😺backup"
#-------------------------------------------------------S

"Data_Highway":Data_Highway,#Web
"Data_basic": Data_basic,                     
"Data_select": Data_select,
#"Data_chx_Merge":Data_chx_Merge,


"sum_TextEncode": sum_TextEncode,
"sum_lora": sum_lora,


"sum_stack_QwenEditPlus":sum_stack_QwenEditPlus,
"sum_QwenImage2": sum_QwenImage2,
"sum_qwenImage21": sum_qwenImage21,
"sum_text_clip_Generate": sum_text_clip_Generate,
"sum_Ref_Mul_Latent": sum_Ref_Mul_Latent,
"sum_H3ImageEdit": sum_H3ImageEdit,
"sum_stack_flux2_Klein": sum_stack_flux2_Klein,
"sum_Flux3_Image": sum_Flux3_Image,


#-sample-------------------------------------------#

 




#"scheduler_ModelAligned": scheduler_ModelAligned,
"scheduler_sigmas2Graph": scheduler_sigmas2Graph,
"scheduler_interactive_sigmas": scheduler_interactive_sigmas,
"Scheduler_MixScheduler": Scheduler_MixScheduler,

#--------***----------------------------#
"basic_Ksampler_simple": basic_Ksampler_simple,  
"basic_Ksampler_full": basic_Ksampler_full, 
"basic_Ksampler_mid": basic_Ksampler_mid,        
"basic_Ksampler_custom": basic_Ksampler_custom,
"basic_Ksampler_adv": basic_Ksampler_adv,
"basic_Ksampler_low_gpu": basic_Ksampler_low_gpu,
"chx_Ksampler_refine": chx_Ksampler_refine,
"chx_ksampler_tile": chx_ksampler_tile,   
"chx_Ksampler_dual_paint": chx_Ksampler_dual_paint, 
"chx_Ksampler_inpaint": chx_Ksampler_inpaint,  
"sampler_DynamicTileSplit": DynamicTileSplit, 
"sampler_DynamicTileMerge": DynamicTileMerge,
"sampler_enhance": sampler_enhance,


#---------control tool------------------------------------------#


"model_patch_controlnet": model_patch_controlnet,
#"pre_qwen_controlnet": pre_qwen_controlnet,    
#"pre_mul_ref_latent": pre_mul_ref_latent,  

"pre_controlnet": pre_controlnet,      
"pre_controlnet_union": pre_controlnet_union, 
"pre_inpaint_sum": pre_inpaint_sum,



"condi_mul_Mulcondi": condi_mul_Mulcondi,   
"condi_advanced_merge":condi_advanced_merge,
"condi_add_Noise": condi_add_Noise,
#---------****------------------



"pre_guide": pre_guide,
"pre_sample_data": pre_sample_data,



#-IPA-------------------------------------------#

"chx_IPA_basic": chx_IPA_basic,
"chx_IPA_faceID": chx_IPA_faceID,
"chx_IPA_faceID_adv": chx_IPA_faceID_adv,
"chx_IPA_XL": chx_IPA_XL,
"chx_IPA_adv":chx_IPA_adv,
"chx_IPA_region_combine": chx_IPA_region_combine,
"chx_IPA_apply_combine": chx_IPA_apply_combine,

"IPA_clip_vision": IPA_clip_vision,



#-stack#-----------------**----------------------------------------------------#

"Stack_latent": Stack_latent,
"Stack_pre_Mark2": Stack_pre_Mark2,

"sum_stack_image": sum_stack_image,   
"Stack_sample_data": Stack_sample_data,
"Stack_LoRA": Stack_LoRA,
"Stack_IPA": Stack_IPA,
"Stack_text": Stack_text,



"Stack_condi": Stack_condi,  
"Stack_ControlNet":Stack_ControlNet,
"Stack_CN_union":Stack_CN_union,   
#"Stack_inpaint": Stack_inpaint,
#"Stack_Redux":Stack_Redux,
"Stack_CN_union3": Stack_CN_union3,



"Stack_VAEDecodeTiled": Stack_VAEDecodeTiled,
"Stack_Ksampler_adv": Stack_Ksampler_adv,
"Stack_Ksampler_basic": Stack_Ksampler_basic,
"Stack_Ksampler_custom": Stack_Ksampler_custom,
"Stack_Ksampler_dual_paint": Stack_Ksampler_dual_paint,
"Stack_Ksampler_highAndLow": Stack_Ksampler_highAndLow,
"Stack_Ksampler_refine": Stack_Ksampler_refine,
"Stack_ksampler_tile":Stack_ksampler_tile,




#-------------wan---------------------------------------



"Stack_GradientAndStroke": Stack_GradientAndStroke,
"Stack_ShadowAndGlow": Stack_ShadowAndGlow,
"Stack_EmbossAndFill": Stack_EmbossAndFill,



#--------AD------------------------------------------


"AD_sch_mask_weigh":AD_sch_mask_weigh,
"AD_sch_IPA": AD_sch_IPA,
"AD_VideoSeg_auto": AD_VideoSeg_auto,
"AD_media_trim_visual": AD_media_trim_visual,
"AD_pingpong_vedio":AD_pingpong_vedio,
"AD_MaskExpandBatch": AD_MaskExpandBatch, 
"AD_ImageExpandBatch": AD_ImageExpandBatch,
"AD_frame_replace": AD_frame_replace,


"AD_MiniMax_Ref2V": AD_MiniMax_Ref2V,
"AD_In_VideoSplit": AD_In_VideoSplit,
"AD_video_merge": AD_video_merge,
"AD_CreateVideo": AD_CreateVideo,
"AD_FILM_VFI":AD_FILM_VFI,



"AD_MinMax_Ref2": AD_MinMax_Ref2,
"AD_MinMax_Ref2_sample": AD_MinMax_Ref2_sample,
"AD_MinMax_FL2": AD_MinMax_FL2,
"AD_Media_editor": AD_Media_editor,

#------------------------------------------------------------------------------
"AD_scail2_generate": AD_scail2_generate,
"AD_scail2_generate_refine": AD_scail2_generate_refine,
"AD_MiniMax_guide": AD_MiniMax_guide,
"AD_MinMax_Ref2_generate_refine": AD_MinMax_Ref2_generate_refine,
"AD_MinMax_Ref2_generate": AD_MinMax_Ref2_generate,
"AD_MinMax_FL2_generate": AD_MinMax_FL2_generate,
#------------------------------------------------------------------------------


"AD_sam_Crop": AD_sam_Crop,
"AD_sam_stitch": AD_sam_stitch,
"AD_Inject_Latent": AD_Inject_Latent,
"AD_Video_color_grad":AD_Video_color_grad,



"Amp_drive_value": Amp_drive_value,
"Amp_drive_String": Amp_drive_String,
"Amp_audio_Normalized": Amp_audio_Normalized,
"Amp_drive_mask": Amp_drive_mask,


#--unpack------------------------------------------#
"param_preset_pack": param_preset,
"param_preset_Unpack": Unpack_param,
"Model_Preset_pack":Model_Preset,
"Model_Preset_Unpack": Unpack_Model,

"CN_preset1_pack": CN_preset1,
"CN_preset1_Unpack": Unpack_CN,
"photoshop_preset_pack": photoshop_preset,
"photoshop_preset_Unpack": Unpack_photoshop,
"pipe_pack": pipe_pack,
"pipe_unpack": pipe_unpack,
"unpack_box2": unpack_box2,


#-------------view-IO-------------------


"view_Data": view_Data,  #wed---
"View_bridge_tentor": View_bridge_tentor,
"view_bridge_image": view_bridge_image,  #wed---
"view_bridge_Text":view_bridge_Text, #wed---
"view_Mask_And_Img": view_Mask_And_Img, #wed---
"view_combo": view_combo,#wed
"view_GetShape": view_GetShape, #wed----utils
"view_Primitive": view_Primitive,#wed----utils

"view_GetWidgetsValues": view_GetWidgetsValues, #wed----utils

"view_GetLength": view_GetLength, #wed----utils
"view_mask": view_mask,
"view_mulView": view_mulView,
"View_video_compare": View_video_compare,
"View_video_combine": View_video_combine,
"View_image_compare": View_image_compare,
"view_node_Script": view_node_Script, 


#-------------输入输出 IO_Port-------------------
"basicIn_clip": basicIn_clip,
"basicIn_input": basicIn_input,
"basicIn_Remap_slide": basicIn_Remap_slide,
"basicIn_int": basicIn_int,
"basicIn_float": basicIn_float,
"basicIn_string": basicIn_string,
"basicIn_Scheduler": basicIn_Scheduler,
"basicIn_Sampler": basicIn_Sampler,
"basicIn_Seed": basicIn_Seed,
"basicIn_Boolean": basicIn_Boolean,
"basicIn_img_INOUT": basicIn_img_INOUT,
"basicIn_mask_INOUT": basicIn_mask_INOUT,

"basicIn_OptionalPass": basicIn_OptionalPass,
"basicIn_Media_Params": basicIn_Media_Params,
#"basicIn_media_unpack": basicIn_media_unpack,
#"basicIn_media": basicIn_media,

"sch_Value":sch_Value,
"sch_text" :sch_text,
"sch_split_text":sch_split_text,   



"IO_Media_Size": IO_Media_Size,
"IO_LoadImgBatch": IO_LoadImgBatch,
"IO_LoadTextBatch": IO_LoadTextBatch,
"IO_LoadVideoBatch": IO_LoadVideoBatch,
"IO_LoadAudioBatch": IO_LoadAudioBatch,

"IO_load_mage": IO_load_mage,

#"IO_ShotCreate": IO_ShotCreate,
#"IO_LoadShotBatch": IO_LoadShotBatch,
"IO_PathProcessor": IO_PathProcessor,
"IO_load_anyimage": IO_load_anyimage,
"IO_store_image": IO_store_image,

"IO_image_select": IO_image_select,
"IO_save_image": IO_save_image,
"IO_save_text": IO_save_text, 
"IO_input_any": IO_input_any,
"IO_RegexPreset": IO_RegexPreset,
#"IO_video_encode": IO_video_encode,
#"IO_ImageSaveOverwrite": IO_ImageSaveOverwrite,

#-------------data-------------------





"type_AnyIndex":type_AnyIndex,
"type_AnyCast": type_AnyCast,
"type_AnyListUnpack": type_AnyListUnpack, 
"type_AnyBatchUnpack": type_AnyBatchUnpack,
"type_SubConvert": type_SubConvert,
"type_ImageAlphaSplit":type_ImageAlphaSplit,
"type_Image_List2Batch":type_Image_List2Batch,


"math_calculate": math_calculate, 
"math_text_compare": math_text_compare,
"math_Remap_data": math_Remap_data,  

"create_mask_batch": create_mask_batch, #wed
"create_image_batch": create_image_batch, #wed
"create_list": create_list,#wed
"create_array": create_array,  #wed


"type_Image_Batch2List":type_Image_Batch2List,
"type_Mask_List2Batch":type_Mask_List2Batch,
"type_Mask_Batch2List":type_Mask_Batch2List,
"type_ListToArray": type_ListToArray, 
"type_ArrayToList": type_ArrayToList,

"list_fliter": list_fliter,
"list_Slice": list_Slice,
"list_value_range": list_value_range,


"array_Slice": array_Slice, 







#---------------model--------

"model_tool_assy":model_tool_assy,
"latent_image2noise": latent_image2noise,
"latent_chx_adjust": latent_chx_adjust,
"latent_minimaxH3_scale": latent_minimaxH3_scale,
"latent_mix2latent": latent_mix2latent,


#----------------image------------------------

"Image_pad_keep": Image_pad_keep,
"Image_pad_adjust": Image_pad_adjust,  
"Image_pad_adjust_restore": Image_pad_adjust_restore,   


#-------------------------------------------------------------


"Image_solo_crop2": Image_solo_crop2,
"Image_solo_stitch": Image_solo_stitch,   
"Image_smooth_blur": Image_smooth_blur,    
"Image_Resize_sum": Image_Resize_sum,    
"Image_Resize_sum_restore":Image_Resize_sum_restore,     

"Image_Pair_Merge": Image_Pair_Merge,  
"Image_Pair_crop": Image_Pair_crop, 




#--------------layer----------------------------------------------

"Image_transform_layer":Image_transform_layer,  




#--------------resize-----------------------------------------------
"Image_CnMap_Resize": Image_CnMap_Resize,
"Image_safe_size":Image_safe_size,


"Image_precision_Converter":Image_precision_Converter,  

"Image_UpscaleModel": Image_UpscaleModel,    
"Image_Solo_data":Image_Solo_data,
"Image_Resize_sum_data":Image_Resize_sum_data,

#-------------------------------------------------------------


"Image_merge2image": Image_merge2image,
"Image_effect_Load": Image_effect_Load,
"Image_Channel_Apply": Image_Channel_Apply,   
"Image_Detail_HL_frequencye": Image_Detail_HL_frequencye,
"Image_CnMapMix":Image_CnMapMix, 

"color_brightGradient":color_brightGradient,
"color_RadiaBrightGradient":color_RadiaBrightGradient,

"color_OneColor_replace": color_OneColor_replace,
"color_OneColor_keep": color_OneColor_keep,     
"color_TransforTool": color_TransforTool,
"color_balance_adv": color_balance_adv,
"color_Fragment": color_Fragment,


"color_adjust_HSL": color_adjust_HSL,
"color_adjust_HDR": color_adjust_HDR,
"color_match_adv":color_match_adv,
"color_transferColor": color_transferColor,

"color_ImageCurve": color_ImageCurve,
"color_select": color_select,  
"color_RadiaGradient_visual": color_RadiaGradient_visual,
"color_lineGradient_visual": color_lineGradient_visual,
"color_adjust_HSL_visual": color_adjust_HSL_visual,
"color_adjust_HDR_visual": color_adjust_HDR_visual,
"color_match_adv_visual":color_match_adv_visual,

"Image_Detail_HL_frequencye_visual": Image_Detail_HL_frequencye_visual,
"Image_CnMapMix_visual":Image_CnMapMix_visual, 
"Image_crop_visual": Image_crop_visual,
"Image_mask_crop_visual": Image_mask_crop_visual,
"Image_transform_layer_visual": Image_transform_layer_visual,
"Image_expand_canvase_visual": Image_expand_canvase_visual,

"Image_detail_recover": Image_detail_recover,
#---ImgBatch-------------------------------------------


"Image_batch_select": Image_batch_select,
"Image_batch_composite": Image_batch_composite,

#----------------Coordinate--------

"Coordinate_SplitIndex":Coordinate_SplitIndex,
"Coordinate_Generator":Coordinate_Generator,
"Coordinate_fromImage":Coordinate_fromImage,
"Coordinate_MarkRender":Coordinate_MarkRender,
"Coordinate_fromMask":Coordinate_fromMask,
"Coordinate_pointCombine":Coordinate_pointCombine,
"Coordinate_create_mask":Coordinate_create_mask,
"Coordinate_loadImage":Coordinate_loadImage,#错开
"Coordinate_Index2Text":Coordinate_Index2Text,
"Bbox_BboxToStr":Bbox_BboxToStr,
"Bbox_strToBbox":Bbox_strToBbox,



#----------------imgEffect--------

"create_lineGradient": create_lineGradient,
"create_RadialGradient": create_RadialGradient,
"create_mulcolor_img": create_mulcolor_img,   

"stack_Mask2color": stack_Mask2color,

"Image_Panorama": Image_Panorama,
"Image_Panorama_Seam": Image_Panorama_Seam,
"lay_edge_cut": lay_edge_cut, 
"lay_text_sum": lay_text_sum, 
"lay_text_sum_mul": lay_text_sum_mul,




"lay_image_grid_note": lay_image_grid_note,
"lay_mul_image":lay_mul_image,


"texture_Offset": texture_Offset,
"texture_create": texture_create,
"texture_Ksampler": texture_Ksampler,
"texture_render":texture_render,



"fx_KandinskySR": fx_KandinskySR,



#-----------------mask----------------------

"create_Mask_match_shape2": create_Mask_match_shape2,
"create_mask_solo": create_mask_solo,  

"Mask_image2mask": Mask_image2mask,  
"Mask_Remove_bg2": Mask_Remove_bg2,
"Mask_split_mulMask":Mask_split_mulMask,   
"Mask_splitMask_by_color": Mask_splitMask_by_color,  


"Mask_transform_sum":Mask_transform_sum, 
"Mask_simple_adjust":Mask_simple_adjust,
"mask_sam_detctor": mask_sam_detctor,

#----------***------------------

"create_AD_mask": create_AD_mask,
"create_mask_array": create_mask_array,  


"Mask_math": Mask_math,
"Mask_splitMask":Mask_splitMask,          

"Mask_FaceSegment": Mask_FaceSegment,
"Mask_ClothesSegment": Mask_ClothesSegment,
"Mask_BodySegment": Mask_BodySegment,


#----------prompt----------------



#"excel_Prompter":excel_Prompter,       
"excel_row_diff":excel_row_diff,
"excel_column_diff":excel_column_diff,         
"excel_insert_image_easy":excel_insert_image_easy,
"excel_search_data":excel_search_data,
"excel_read_easy":excel_read_easy,
"excel_write_data_easy":excel_write_data_easy,



"text_Prompt_library": text_Prompt_library,
"text_sum": text_sum,#web
#"text_sum_edit": text_sum_edit,
"text_converter":text_converter, 
"text_filter":text_filter,  
"text_Splitter":text_Splitter,
"text_modifier":text_modifier,
"text_wildcards":text_wildcards,
"text_mul_Join":text_mul_Join,
"text_loadText": text_loadText,    

"text_StrMatrix":text_StrMatrix,

"text_clip_Generate":text_clip_Generate,
"text_MinimaxH3":text_MinimaxH3,
"text_interPrompt":text_interPrompt,


"AI_web_tool": AI_web_tool,
"AI_DoubaoWebPreview": AI_DoubaoWebPreview,
"AI_PresetSave":AI_PresetSave,

"AI_Qwen":AI_Qwen,
"AI_Qwen_text":AI_Qwen_text,
"AI_Qwen_skill":AI_Qwen_skill,

"AI_Ollama_image":AI_Ollama_image,
"AI_Ollama_text": AI_Ollama_text,
"Ai_Ollama_RunModel":Ai_Ollama_RunModel,
"AI_ModelScopeImageEdit": AI_ModelScopeImageEdit,
"AI_ModelScope_image": AI_ModelScope_image,
"AI_ModelScopeT2I": AI_ModelScopeT2I,
"AI_ModelScope_text": AI_ModelScope_text,

"ChineseToEnglish":ChineseToEnglish,








#---****------------------



#------------------------流程相关-------------------------

"flow_judge_output":flow_judge_output,
"flow_judge_input":flow_judge_input,
"flow_switch_input":flow_switch_input,
"flow_switch_output":flow_switch_output,
"flow_BooleanSwitch":flow_BooleanSwitch,


"flow_low_gpu":flow_low_gpu,
"flow_bridge_image":flow_bridge_image,
"flow_case_tentor":flow_case_tentor,
"flow_frame_slice":flow_frame_slice,


"flow_stage_begin":flow_stage_begin,
"flow_stage_end":flow_stage_end,

"IO_Load_Tensor":IO_Load_Tensor,
"IO_Save_Tensor":IO_Save_Tensor,

"flow_stage_collect_single":flow_stage_collect_single,
"flow_stage_collect_multi":flow_stage_collect_multi,
"flow_stage_list":flow_stage_list,
"flow_stage_unpack":flow_stage_unpack,
"flow_stage_tentor_load":flow_stage_tentor_load,
"flow_stage_index_switch":flow_stage_index_switch,


"flow_workflow_save_gate":flow_workflow_save_gate,
#"flow_workflow_save_image_no_metadata":flow_workflow_save_image_no_metadata,
"flow_stage_odd_even_hold":flow_stage_odd_even_hold,
"flow_forStart": flow_forStart,
"flow_forEnd": flow_forEnd,
"flow_sch_control":flow_sch_control,      #  CATEGORY = "Apt_Preset/flow/other"
"flow_whileStart": flow_whileStart,
"flow_whileEnd": flow_whileEnd,

"flow_AutoShutdown": flow_AutoShutdown,   
"flow_tensor_Unify":flow_tensor_Unify, 
"flow_ChangeDetector":flow_ChangeDetector,
"flow_team_control":flow_team_control,

#----------------------外部导入节点-register-----------------------

"InputShareNode": InputShareNode,
"flow_createbatch": flow_createbatch,      # CATEGORY = "Apt_Preset/stack/register"
"Easy_QwenEdit2509": Easy_QwenEdit2509,

#----------------------外部导入节点-----------------------




#region------------------------准备废弃-------------------------
"type_Image_List2Batch_adv":type_Image_List2Batch_adv,
"flow_QueueTrigger":flow_QueueTrigger,


"IO_EasyMark": IO_EasyMark,
"Image_Resize2": Image_Resize2,#(Deprecated)

"Data_sampleData": Data_sampleData,#(Deprecated)
"Data_presetData":Data_presetData,#(Deprecated)

"img_effect_CircleWarp": img_effect_CircleWarp,#(Deprecated)
"img_effect_Stretch": img_effect_Stretch,#(Deprecated)
"img_effect_WaveWarp": img_effect_WaveWarp,#(Deprecated)
"img_effect_Liquify": img_effect_Liquify,#(Deprecated)


"load_Nanchaku":load_Nanchaku,
"load_GGUF": UnetLoaderGGUF2,


#------------------------隐藏节点-------------------------
#(Deprecated) TITLE = "load_FLUX (Deprecated)"    CATEGORY = "Apt_Preset/🚫Deprecated/🚫"
#"sum_stack_Wan": sum_stack_Wan,
#"Stack_WanFunControlToVideo": Stack_WanFunControlToVideo,
#"Stack_Wan22FunControlToVideo": Stack_Wan22FunControlToVideo,
#"Stack_WanFunInpaintToVideo": Stack_WanFunInpaintToVideo,
#"Stack_WanImageToVideo": Stack_WanImageToVideo,
#"Stack_WanFirstLastFrameToVideo": Stack_WanFirstLastFrameToVideo,
#"Stack_WanVaceToVideo": Stack_WanVaceToVideo,
#"Stack_WanAnimateToVideo": Stack_WanAnimateToVideo,
#"Stack_WanCameraImageToVideo": Stack_WanCameraImageToVideo,
#"Stack_WanTrackToVideo": Stack_WanTrackToVideo,
#"Stack_WanSoundImageToVideo": Stack_WanSoundImageToVideo,
#"Stack_WanSoundImageToVideoExtend": Stack_WanSoundImageToVideoExtend,
#"Stack_WanHuMoImageToVideo": Stack_WanHuMoImageToVideo,
#"Stack_WanPhantomSubjectToVideo": Stack_WanPhantomSubjectToVideo,

#"model_Regional": model_Regional,
#"Apply_IPA": Apply_IPA,
#"Apply_adv_CN": Apply_adv_CN,
#"Apply_condiStack": Apply_condiStack,
#"Apply_textStack": Apply_textStack,
#"Apply_Redux": Apply_Redux,
#"Apply_latent": Apply_latent,
#"Apply_CN_union":Apply_CN_union,
#"Apply_ControlNetStack": Apply_ControlNetStack,
#"Apply_LoRAStack": Apply_LoRAStack,
#"text_CSV_load": text_CSV_load,
#"lay_compare_img": lay_compare_img,
#"lay_iamge_conbine":lay_iamge_conbine,

#"TY_ExecutionTime": ExecutionTime,
#endregion------------------------隐藏节点-------------------------


# ---- MiniMax H3 ----



}



NODE_DISPLAY_NAME_MAPPINGS = {
    "TY_ExecutionTime": "Execution Time",
    "basicIn_media": "basicIn_media",

    "AD_MinMax_Ref2_generate": "AD_MinMax_Ref2_generate_废弃",
    "AD_MinMax_FL2_generate": "AD_MinMax_FL2_generate_废弃",
    "AD_MinMax_Ref2_generate_refine": "AD_MinMax_Ref2_generate_refine_废弃",

}













