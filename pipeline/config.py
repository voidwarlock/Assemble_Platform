from yacs.config import CfgNode as CN

# Miscellaneous configs
_C = CN()

# Model related
_C.model = CN()
_C.model.vision_encoder  = './match_model/dinov2-base'
_C.model.channel     = 21
_C.model.pc_feat_dim = 512 
_C.model.color_dim   = 128 
_C.model.hidden_dim  = 1024 
_C.model.out_dim     = 768
_C.model.k           = 4



def get_cfg_defaults():
    return _C.clone()