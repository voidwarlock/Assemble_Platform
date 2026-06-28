import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch_scatter import scatter_sum, scatter_max

EPS = 1e-6



def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    idx = pairwise_distance.topk(k=k, dim=-1)[1]  # (batch_size, num_points, k)
    return idx

def get_graph_feature(x, k=20, idx=None, x_coord=None):
    batch_size = x.size(0)
    num_points = x.size(3)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        if x_coord is None:  # dynamic knn graph
            idx = knn(x, k=k)
        else:  # fixed knn graph with input point coordinates
            idx = knn(x_coord, k=k)
    else:
        k = idx.size(2)
    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = idx + idx_base

    idx = idx.view(-1)

    _, num_dims, _ = x.size()
    num_dims = num_dims // 3

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims, 3)
    x = x.view(batch_size, num_points, 1, num_dims, 3).expand(-1, -1, k, -1, -1)

    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 4, 1, 2).contiguous()

    return feature


def compute_superpoint_centers(x, super_labels, S, pad_mask=None):
    bs, _, _, N = x.shape
    EPS = 1e-8
    
    s_labels = super_labels.view(bs, 1, 1, N)
    
    point_sum = scatter_sum(x, s_labels, dim=-1, dim_size=S) 

    if pad_mask is not None:
        m = pad_mask.view(bs, 1, 1, N).float()
    else:
        m = torch.ones((bs, 1, 1, N), device=x.device, dtype=x.dtype)
        
    num_sum = scatter_sum(m, s_labels, dim=-1, dim_size=S)

    super_center = point_sum / (num_sum + EPS)

    return super_center



def global_pool(x, pad_mask=None):

    if pad_mask is not None:
        if x.dim() == 3:
            m = pad_mask[:, None, :]          # [B, 1, N]
        elif x.dim() == 4:
            m = pad_mask[:, None, None, :]    # [B, 1, 1, N]
        else:
            raise ValueError(f"x.dim() must be 3 or 4, got {x.dim()}")
        
        x_sum = torch.sum(x, dim=-1, keepdim=True)
        num_valid = torch.sum(m, dim=-1, keepdim=True) + 1e-6
        return (x_sum / num_valid).squeeze(-1)
    else:
        return x.mean(dim=-1, keepdim=False)


class VNLinearLeakyReLU(nn.Module):
    def __init__(self, in_channels, out_channels, dim=5, negative_slope=0.2, share_nonlinearity=False):
        super(VNLinearLeakyReLU, self).__init__()
        self.dim = dim
        self.negative_slope = negative_slope

        self.map_to_feat = nn.Linear(in_channels, out_channels, bias=False)
        #self.batchnorm = VNBatchNorm(out_channels, dim=dim)
        self.layernorm = VNLayerNorm(out_channels, dim)

        if share_nonlinearity == True:
            self.map_to_dir = nn.Linear(in_channels, 1, bias=False)
        else:
            self.map_to_dir = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x, pad_mask=None):
        '''
        x: point features of shape [B, N_feat, 3, N_samples, ...]
        '''
        # Linear
        p = self.map_to_feat(x.transpose(1, -1)).transpose(1, -1)
        # LayerNorm
        p = self.layernorm(p, pad_mask)
        # LeakyReLU
        d = self.map_to_dir(x.transpose(1, -1)).transpose(1, -1)
        dotprod = (p * d).sum(2, keepdims=True)
        mask = (dotprod >= 0).float()
        d_norm_sq = (d * d).sum(2, keepdims=True)
        x_out = self.negative_slope * p + (1 - self.negative_slope) * (
                    mask * p + (1 - mask) * (p - (dotprod / (d_norm_sq + EPS)) * d))
        
        if pad_mask is not None:
            m = pad_mask.view(x.size(0), 1, 1, x.size(3))
            if self.dim == 5:
                m = m.unsqueeze(-1)
            x_out = x_out * m
        return x_out 


class VNBatchNorm(nn.Module):
    def __init__(self, num_features, dim):
        super(VNBatchNorm, self).__init__()
        self.dim = dim
        if dim == 3 or dim == 4:
            self.bn = nn.BatchNorm1d(num_features)
        elif dim == 5:
            self.bn = nn.BatchNorm2d(num_features)

    def forward(self, x):
        '''
        x: point features of shape [B, N_feat, 3, N_samples, ...]
        '''
        # norm = torch.sqrt((x*x).sum(2))
        norm = torch.norm(x, dim=2) + EPS
        norm_bn = self.bn(norm)
        norm = norm.unsqueeze(2)
        norm_bn = norm_bn.unsqueeze(2)
        x = x / norm * norm_bn

        return x
    
class VNLayerNorm(nn.Module):
    def __init__(self, num_features, dim):
        super(VNLayerNorm, self).__init__()
        # LN 处理的是 [C, N, k] 维度
        self.dim = dim
        self.reduce_dims = list(range(1, dim - 1))
        if dim == 5:
            self.gamma = nn.Parameter(torch.ones(1, num_features, 1, 1))
            self.beta = nn.Parameter(torch.zeros(1, num_features, 1, 1))
        elif dim == 4:
            self.gamma = nn.Parameter(torch.ones(1, num_features, 1))
            self.beta = nn.Parameter(torch.zeros(1, num_features, 1))
        else:
            self.gamma = nn.Parameter(torch.ones(1, num_features))
            self.beta = nn.Parameter(torch.zeros(1, num_features))            

    def forward(self, x, pad_mask=None):  
        # x: [B, C, 3, N, k]
        norm = torch.norm(x, dim=2) # [B, C, N, k]

        if pad_mask is not None:
            if self.dim == 3:
                print("That's weird")
                pass
            m = pad_mask.view(norm.size(0), 1, norm.size(2))   # [B, 1, N, 1]
            if self.dim == 5:
                m = m.unsqueeze(-1)
                
            norm = norm * m      # [B, C, N, k]
            num_valid = m.sum(dim=self.reduce_dims, keepdim=True) * norm.size(1) * (norm.size(3) if self.dim == 5 else 1) + EPS   # (B, 1, 1, 1)
            norm_mean = norm.sum(dim=self.reduce_dims, keepdim=True) / num_valid   # (B, 1, 1, 1) 
            norm_var = (norm.pow(2).sum(dim=self.reduce_dims, keepdim=True) / num_valid) - norm_mean.pow(2)
            norm_var = torch.clamp(norm_var, min=0.0)
            norm_ln = (norm - norm_mean) / torch.sqrt(norm_var + EPS)
            norm_ln = (norm_ln * self.gamma + self.beta) * m        
        else:
            norm_ln = F.layer_norm(norm, list(norm.shape[1:]))   #[B, C, N, K]
            norm_ln = norm_ln * self.gamma + self.beta
        
        norm = norm.unsqueeze(2)
        norm_ln = norm_ln.unsqueeze(2)
        x = x / (norm + EPS) * norm_ln
        return x


class VNMaxPool(nn.Module):
    def __init__(self, in_channels):
        super(VNMaxPool, self).__init__()
        self.map_to_dir = nn.Linear(in_channels, in_channels, bias=False)

    def forward(self, x):
        '''
        x: point features of shape [B, N_feat, 3, N_samples, ...]
        '''
        d = self.map_to_dir(x.transpose(1, -1)).transpose(1, -1)
        dotprod = (x * d).sum(2, keepdims=True)
        idx = dotprod.max(dim=-1, keepdim=False)[1]
        index_tuple = torch.meshgrid([torch.arange(j) for j in x.size()[:-1]]) + (idx,)
        x_max = x[index_tuple]
        return x_max


class VNMeanPool(nn.Module):
    def __init__(self, dim = -1, keepdim = False):
        super(VNMeanPool, self).__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x):
        return x.mean(dim=self.dim, keepdim=self.keepdim)



class SuperMeanPool(nn.Module):
    def __init__(self, channel, min_weight = 0.02):
        super(SuperMeanPool, self).__init__()
        self.min_weight = min_weight
        self.map_to_dir = nn.Linear(channel, channel, bias=False)


    def forward(self, x, super_mask, S, pad_mask=None):
        bs, _, _, N = x.shape
        d = self.map_to_dir(x.transpose(1,-1)).transpose(1,-1)
        score = torch.mean(torch.sum((x * d), dim=2), dim=1)    #(bs, N)
        weight = (self.min_weight + ((1 - self.min_weight) * torch.sigmoid(score))).unsqueeze(1).unsqueeze(2) # (bs, 1, 1, N)

        if pad_mask is not None:
            m = pad_mask.view(bs, 1, 1, N)
            weight = weight * m

        s_mask = super_mask.view(bs, 1, 1, N)
        weighted_x = x * weight
        x_out_sum = scatter_sum(weighted_x, s_mask, dim=-1, dim_size=S) # (bs, C, 3, S)
        weight_sum = scatter_sum(weight, s_mask, dim=-1, dim_size=S) # (bs, 1, 1, S)

        x_out = x_out_sum / (weight_sum + EPS)
        
        return x_out
    

class SuperMaxPool(nn.Module):
    def __init__(self, channel):
        super(SuperMaxPool, self).__init__()
        self.map_to_dir = nn.Linear(channel, channel, bias=False)

    def forward(self, x, super_mask, S, pad_mask=None, pad_mask_out=None):
        bs, C, _, N = x.shape          # (bs, C, 3, N)
        d = self.map_to_dir(x.transpose(1,-1)).transpose(1,-1)
        weight = torch.mean(torch.sum((x * d), dim=2), dim=1)    #(bs, N)

        if pad_mask is not None:
            weight = weight.masked_fill(pad_mask == 0, -1e9)

        _, max_indices = scatter_max(weight, super_mask, dim=-1, dim_size=S) # (bs, S)

        max_indices[max_indices == N] = 0

        max_indices = max_indices.unsqueeze(1).unsqueeze(2).expand(-1, C, 3, -1) # (bs, C, 3, S)
        x_out = torch.gather(x, dim=-1, index=max_indices)        # (bs, C, 3, S)

        if pad_mask_out is not None:
            x_out = x_out * pad_mask_out.view(bs,1,1,S)
        
        return x_out
    
    
class SuperUpsample(nn.Module):
    def __init__(self):
        super(SuperUpsample, self).__init__()

    def forward(self, x, super_mask, pad_mask=None):
        bs, C, _, _ = x.shape
        s_index = super_mask.view(bs, 1, 1, -1).expand(-1, C, 3, -1)
        x_out = torch.gather(x, dim=3, index=s_index)

        if pad_mask is not None:
            x_out = x_out * pad_mask.view(bs, 1, 1, -1)

        return x_out



class VNStdFeature(nn.Module):
    def __init__(self, in_channels, dim=3, normalize_frame=False, negative_slope=0.2):
        super(VNStdFeature, self).__init__()
        self.dim = dim
        self.normalize_frame = normalize_frame

        self.vn1 = VNLinearLeakyReLU(in_channels, in_channels // 2, dim=dim, negative_slope=negative_slope)
        self.vn2 = VNLinearLeakyReLU(in_channels // 2, in_channels // 4, dim=dim, negative_slope=negative_slope)
        if normalize_frame:
            self.vn_lin = nn.Linear(in_channels // 4, 2, bias=False)
        else:
            self.vn_lin = nn.Linear(in_channels // 4, 3, bias=False)

    def forward(self, x, pad_mask=None):
        '''
        x: point features of shape [B, N_feat, 3, N_samples, ...]
        '''
        z0 = self.vn1(x, pad_mask)
        z0 = self.vn2(z0, pad_mask)
        z0 = self.vn_lin(z0.transpose(1, -1)).transpose(1, -1)

        if self.normalize_frame:
            # make z0 orthogonal. u2 = v2 - proj_u1(v2)
            v1 = z0[:, 0, :]
            # u1 = F.normalize(v1, dim=1)
            v1_norm = torch.sqrt((v1 * v1).sum(1, keepdims=True))
            u1 = v1 / (v1_norm + EPS)
            v2 = z0[:, 1, :]
            v2 = v2 - (v2 * u1).sum(1, keepdims=True) * u1
            # u2 = F.normalize(u2, dim=1)
            v2_norm = torch.sqrt((v2 * v2).sum(1, keepdims=True))
            u2 = v2 / (v2_norm + EPS)

            # compute the cross product of the two output vectors
            u3 = torch.cross(u1, u2)
            z0 = torch.stack([u1, u2, u3], dim=1).transpose(1, 2)
        else:
            z0 = z0.transpose(1, 2)

        return z0


class VNCrossAttention(nn.Module):

    def __init__(self, n_head, feat_dim, channel):
        super(VNCrossAttention, self).__init__()
        self.n_head = n_head
        self.d_model = channel // n_head
        self.w_q = nn.Linear(feat_dim, channel, bias=False)
        self.w_k = nn.Linear(feat_dim, channel, bias=False)
        self.w_v = nn.Linear(feat_dim, channel, bias=False)
        self.softmax = nn.Softmax(dim=-1)
        self.w_concat = nn.Linear(channel, channel, bias=False)

    def forward(self, x_q, x_kv, mask_q=None, mask_kv=None):    # [bs, N, C, 3],  [bs, M, C, 3]
        q, k, v = self.w_q(x_q.transpose(2,3)).transpose(2,3), self.w_k(x_kv.transpose(2,3)).transpose(2,3), self.w_v(x_kv.transpose(2,3)).transpose(2,3)
        q, k, v = self.split(q), self.split(k), self.split(v)

        out, _ = self.attention(q, k, v, mask_kv)
        out = self.concat(out)
        if mask_q is not None:
            bs, N = mask_q.shape
            out = out * mask_q.view(bs, N, 1, 1)
        out = self.w_concat(out.transpose(2,3)).transpose(2,3)
        
        return out   # [bs, N, C, 3]   

    def split(self, x):

        bs, N, _, _ = x.shape
        x = x.contiguous().view(bs, N, self.n_head, self.d_model, 3).transpose(1, 2)
        return x   # [bs, n_head, N, D, 3]


    def attention(self, q, k, v, mask_kv=None):
        score = torch.einsum('bhndc, bhmdc -> bhnm', q, k) / math.sqrt(self.d_model * 3)

        if mask_kv is not None:
            bs, M = mask_kv.shape
            mask_kv = mask_kv.view(bs, 1, 1, M)
            score = score.masked_fill(mask_kv == 0, -1e9)

        score = self.softmax(score)

        out = torch.einsum('bhnm, bhmdc -> bhndc', score, v)
        return out, score


    def concat(self, x):
        bs, _, N, _, _ = x.shape
        x = x.transpose(1, 2).contiguous().view(bs, N, self.n_head * self.d_model, 3)
        return x
    
