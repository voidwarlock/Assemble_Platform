import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel
from PIL import Image


class PicEncoder(nn.Module):
    def __init__(self, out_dim, model_name, freeze=True):
        super().__init__()

        self.processor = AutoImageProcessor.from_pretrained(model_name)

        self.backbone = AutoModel.from_pretrained(model_name)

        hidden_dim = self.backbone.config.hidden_size

        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim)
        )

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, images):
        """
        images:
            [B,3,H,W] tensor

        return:
            cls_feat     [B,C]
            patch_feat   [B,N,C]
        """

        outputs = self.backbone(pixel_values=images)

        tokens = outputs.last_hidden_state
        cls_feat = self.proj(tokens[:, 0])

        return cls_feat

    @torch.no_grad()
    def encode_pil(self, image_path, device="cuda"):
        image = Image.open(image_path).convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        pixel_values = inputs["pixel_values"].to(device)

        self.to(device)
        self.eval()

        return self(pixel_values)