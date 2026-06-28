import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


import os
from match_model.pc_encoder.vn_encoder import VN_DGCNN_Encoder, GlobalEncoder
from match_model.pic_encoder.pic_encoder import PicEncoder


class MatchingNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = self.init_encoder()
        self.vision_encoder = self.init_vision_encoder()
        self.global_encoder = self.init_global_encoder()
        self.iter_counts = 0
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))


    def init_encoder(self):
        encoder = VN_DGCNN_Encoder(channel=self.cfg.model.channel, feat_dim=self.cfg.model.pc_feat_dim)
        return encoder
    

    def init_vision_encoder(self):
        encoder = PicEncoder(model_name=self.cfg.model.vision_encoder, out_dim=self.cfg.model.out_dim, freeze=True)
        return encoder
    
    def init_global_encoder(self):
        feat_dim = self.cfg.model.pc_feat_dim * 2 * 3
        global_encoder = GlobalEncoder(feat_dim=feat_dim, color_dim=self.cfg.model.color_dim, hidden_dim=self.cfg.model.hidden_dim, out_dim=self.cfg.model.out_dim)
        return global_encoder

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.cfg.optimizer.lr,
            weight_decay=self.cfg.optimizer.weight_decay,
        )
        return optimizer
    
    def contrastive_loss(self, pc_embed, pic_embed):

        logit_scale = self.logit_scale.exp().clamp(max=100)

        logits_per_pc = logit_scale * pc_embed @ pic_embed.t()

        logits_per_pic = logits_per_pc.t()

        labels = torch.arange(
            pc_embed.shape[0],
            device=pc_embed.device
        )

        loss_pc = F.cross_entropy(
            logits_per_pc,
            labels
        )

        loss_pic = F.cross_entropy(
            logits_per_pic,
            labels
        )

        return (loss_pc + loss_pic) / 2
    

    def calculate_acc(self, pc_embed, pic_embed):

        sim = pc_embed @ pic_embed.T

        pred_pc = sim.argmax(dim=1)
        pred_img = sim.argmax(dim=0)

        gt = torch.arange(pc_embed.shape[0], device=pc_embed.device)

        acc_pc = (pred_pc == gt).float().mean()
        acc_img = (pred_img == gt).float().mean()

        return acc_pc, acc_img
    

    @torch.no_grad()
    def calculate_recall(self, pc_embed, pic_embed, k=5):

        sim = pc_embed @ pic_embed.T

        bs = sim.shape[0]

        gt = torch.arange(bs, device=sim.device)

        k = min(k, bs)
        # PC -> IMG
        topk_pc = sim.topk(k, dim=1).indices
        recall_pc = (topk_pc == gt.unsqueeze(1)).any(dim=1).float().mean()

        # IMG -> PC
        topk_img = sim.T.topk(k, dim=1).indices
        recall_img = (topk_img == gt.unsqueeze(1)).any(dim=1).float().mean()

        return recall_pc, recall_img



    def forward(self, pc, color, pic, knn_ids, super_masks, pad_masks, max_levels):

        _, Gp = self.encoder(pc, knn_ids, super_masks, pad_masks, max_levels)   # (bs, featdim*2, 3, N)   # (bs, featdim*2, 3, N)
        pc_embed = self.global_encoder(Gp, color, pc_mask = pad_masks[1], color_mask = pad_masks[0])    # (bs, out_dim)

        pic_embed = self.vision_encoder(pic)    # (bs, out_dim)

        pc_embed = F.normalize(pc_embed, dim=-1)
        pic_embed = F.normalize(pic_embed, dim=-1)
    
        pred_dict = {
            "pc_embed": pc_embed,
            "pic_embed": pic_embed
        }
        return pred_dict


    def training_step(self, batch_data):
        self.iter_counts += 1
        inform = self.forward_pass(batch_data, mode='train')
        return inform
    
    def val_step(self, batch_data):
        self.iter_counts += 1
        inform = self.forward_pass(batch_data, mode='val')
        return inform
                

    def forward_pass(self, batch_data, mode):
     
        pred_data = self.forward(batch_data['pc'], batch_data['color'], batch_data['pic'],
                                 batch_data['knn_ids'], batch_data['super_masks'], 
                                 batch_data['padding_masks'], batch_data['max_levels'])
        
        loss = self.contrastive_loss(
            pred_data["pc_embed"],
            pred_data["pic_embed"]
        )

        acc_pc, acc_img = self.calculate_acc(
            pred_data["pc_embed"],
            pred_data["pic_embed"]
        )

        inform_dict = {
            "pc_embed": pred_data["pc_embed"],
            "pic_embed": pred_data["pic_embed"],
            "loss": loss,
            "acc_pc": acc_pc,
            "acc_img": acc_img
        }

        if mode == 'val':
            k=self.cfg.model.k
            recall_pc, recall_img = self.calculate_recall(
                pred_data["pc_embed"],
                pred_data["pic_embed"],
                k=k
            )

            inform_dict[f"recall{k}_pc"] = recall_pc
            inform_dict[f"recall{k}_img"] = recall_img

        return inform_dict
    

    @torch.no_grad()
    def encode_pc(self, pc, color, knn_ids, super_masks, pad_masks, max_levels):

        _, Gp = self.encoder(pc, knn_ids, super_masks, pad_masks, max_levels)

        pc_embed = self.global_encoder(Gp, color, pad_masks[1])

        return F.normalize(pc_embed, dim=-1)


    @torch.no_grad()
    def encode_pic(self, pic):

        pic_embed = self.vision_encoder(pic)

        return F.normalize(pic_embed, dim=-1)