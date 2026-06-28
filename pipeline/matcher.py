import torch
import torch.nn.functional as F
import numpy as np

from PIL import Image
from scipy.optimize import linear_sum_assignment
import torchvision.transforms as T

from pipeline.config import get_cfg_defaults

import sys
from pathlib import Path

parent_dir = Path(__file__).resolve().parents[1]

parent_dir_str = str(parent_dir)
if parent_dir_str not in sys.path:
    sys.path.append(parent_dir_str)

from match_model.model.network import MatchingNet


class Matcher:

    def __init__(self, cfg_file, ckpt_path, device="cuda"):
        self.device = torch.device(device)

        cfg = get_cfg_defaults()
        cfg.merge_from_file(cfg_file)

        self.model = MatchingNet(cfg)

        state_dict = torch.load(ckpt_path, map_location=self.device)

        self.model.load_state_dict(state_dict)

        self.model.to(self.device)
        self.model.eval()

        self.pic_transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    @torch.no_grad()
    def encode_single_part(self, xyz, rgb, super_masks, knn_ids, num_levels):

        pc = torch.tensor(xyz.T, dtype=torch.float32).unsqueeze(0).to(self.device)
        color = torch.tensor(rgb.T, dtype=torch.float32).unsqueeze(0).to(self.device)
        pc_super_masks = [torch.from_numpy(x.astype(np.int32)).long().unsqueeze(0).to(self.device) for x in super_masks]
        pc_knn_ids = [torch.from_numpy(x).long().unsqueeze(0).to(self.device) for x in knn_ids]
        padding_masks = [torch.ones(1, n, dtype=torch.float32).to(self.device) for n in num_levels]
        max_levels = torch.tensor(num_levels, dtype=torch.long).to(self.device)

        ########################################
        # encoder
        ########################################
        pc_embed = self.model.encode_pc(pc, color, pc_knn_ids, pc_super_masks, padding_masks, max_levels)

        return pc_embed.squeeze(0)

    @torch.no_grad()
    def encode_single_image(self, img):

        img = self.pic_transform(img).unsqueeze(0).to(self.device)
        img_embed = self.model.encode_pic(img)

        return img_embed.squeeze(0)

    @torch.no_grad()
    def match(self, pointcloud_data, images):

        pc_embeds = []
        for pc_data in pointcloud_data:
            xyz = pc_data['pointcloud']
            rgb = pc_data['color']
            super_masks = pc_data['super_masks']
            knn_ids = pc_data['knn_ids']
            num_levels = pc_data['num_levels']
            pc_emb = self.encode_single_part(xyz, rgb, super_masks, knn_ids, num_levels)
            pc_embeds.append(pc_emb)

        pc_embeds = torch.stack(pc_embeds, dim=0)

        img_embeds = []
        part_ids = []
        for image in images:
            part_id, img = image
            pic_emb = self.encode_single_image(img)
            part_ids.append(part_id)
            img_embeds.append(pic_emb)

        img_embeds = torch.stack(img_embeds, dim=0)
        
        sim = pc_embeds @ img_embeds.T

        best_img_idx = sim.argmax(dim=1)
        best_score = sim.max(dim=1).values


        result = {}

        for part_id in part_ids:
            result[part_id] = []

        for pc_id in range(len(pointcloud_data)):

            img_idx = best_img_idx[pc_id].item()

            result[part_ids[img_idx]].append(
                {
                    "pc_id": pc_id,
                    "score": float(best_score[pc_id])
                }
            )

        return result
