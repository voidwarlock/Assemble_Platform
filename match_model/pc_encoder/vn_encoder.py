import torch
import torch.nn as nn
import torch.nn.functional as F
from match_model.pc_encoder.vn_layers import *


class VN_DGCNN_Encoder(nn.Module):

    def __init__(self, channel, feat_dim):
        super(VN_DGCNN_Encoder, self).__init__()

        self.feat_dim = feat_dim

        self.conv1 = VNLinearLeakyReLU(2, channel, dim=5)
        self.conv2 = VNLinearLeakyReLU(channel, channel, dim=5)
        self.conv3 = VNLinearLeakyReLU(channel * 2, channel, dim=5)
        self.conv4 = VNLinearLeakyReLU(channel, channel, dim=5)
        self.conv5 = VNLinearLeakyReLU(channel * 2, channel, dim=5)
        self.conv6 = VNLinearLeakyReLU(channel, channel, dim=5)
        self.conv7 = VNLinearLeakyReLU(channel * 3, feat_dim, dim=4, share_nonlinearity=False)
        self.conv8 = VNLinearLeakyReLU(feat_dim * 2, feat_dim * 2, dim=4, share_nonlinearity=False)
        
        self.pool1 = VNMeanPool()
        self.pool2 = VNMeanPool()
        self.pool3 = VNMeanPool()

        self.super_pool1 = SuperMeanPool(channel)
        self.super_pool2 = SuperMeanPool(channel)
        self.super_pool3 = SuperMeanPool(channel)

        self.super_upsample_2_1 = SuperUpsample()
        self.super_upsample_3_2 = SuperUpsample()

        self.layer_norm = VNLayerNorm(feat_dim * 2, dim=4)

        self.VnInv = VNStdFeature(feat_dim, dim=3, normalize_frame=False)

    def forward(self, x, knn_ids, super_masks, pad_masks, num_levels):

        x = x.unsqueeze(1) # (B, 1, 3, N)

        x = get_graph_feature(x, idx=knn_ids[0]) # (B, 2, 3, N, k)

        x = self.conv1(x, pad_masks[0]) # (B, C, 3, N, k)
        x = self.conv2(x, pad_masks[0]) # (B, C, 3, N, k)
        x = self.pool1(x) # (B, C, 3, N)

        x1 = self.super_pool1(x, super_masks[0], num_levels[1], pad_masks[0])

        x = get_graph_feature(x1, idx=knn_ids[1])
        x = self.conv3(x, pad_masks[1])
        x = self.conv4(x, pad_masks[1])
        x = self.pool2(x)

        x2 = self.super_pool2(x, super_masks[1], num_levels[2], pad_masks[1])

        x = get_graph_feature(x2, idx=knn_ids[2])
        x = self.conv5(x, pad_masks[2])
        x = self.conv6(x, pad_masks[2])
        x = self.pool3(x)

        x3 = self.super_pool3(x, super_masks[2], num_levels[3], pad_masks[2])

        x3 = self.super_upsample_3_2(x3, super_masks[2], pad_masks[2])
        x23 = torch.cat([x2, x3], dim=1)
        x23 = self.super_upsample_2_1(x23, super_masks[1], pad_masks[1])
        x123 = torch.cat([x1, x23], dim=1)

        x = self.conv7(x123, pad_masks[1])
        
        global_x = global_pool(x, pad_masks[1])      # (bs, feat_dim, 3)

        z0 = self.VnInv(global_x)      # (bs, 3, 3)

        vec_x = self.conv8(torch.cat([x, global_x.unsqueeze(-1).expand(-1, -1, -1, x.size(-1))], dim=1), pad_masks[1])   # (bs, feat_dim * 2, 3, S)

        vec_x = self.layer_norm(vec_x, pad_masks[1])         # (bs, feat_dim * 2, 3, S)
        
        inv_x = torch.einsum('bijn,bjk->bikn', vec_x, z0)    # (bs, feat_dim * 2, 3, S)

        return vec_x, inv_x
    

class GlobalEncoder(nn.Module):
    def __init__(self, feat_dim, color_dim, hidden_dim, out_dim):
        super(GlobalEncoder, self).__init__()
        self.pc_proj = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.color_proj = nn.Linear(3, color_dim)

        self.proj = nn.Sequential(
            nn.Linear(hidden_dim + color_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x, color, pc_mask=None, color_mask=None):
        bs = x.shape[0]

        G_global = global_pool(x, pc_mask).view(bs, -1)      # (bs, feat_dim * 2 * 3)
        color_global = global_pool(color, color_mask)  # (bs, 3)

        pc_embed = self.pc_proj(G_global)    # (bs, hidden_dim)
        color_embed = self.color_proj(color_global)    # (bs, color_dim)

        final_embed = torch.cat([pc_embed, color_embed], dim=-1)
        final_embed = self.proj(final_embed)    # (bs, out_dim)
        
        return final_embed
