import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from typing import Callable
from timm.models.layers import DropPath
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from einops import rearrange, repeat

def dwt_init(x):
    # x 格式：[B, C, H, W]
    x01 = x[:, :, 0::2, :] / 2 # 偶数行: 0,2,4...
    x02 = x[:, :, 1::2, :] / 2 # 奇数行: 1,3,5...
    x1 = x01[:, :, :, 0::2] # 偶行偶列
    x2 = x02[:, :, :, 0::2] # 奇行偶列
    x3 = x01[:, :, :, 1::2] # 偶行奇列
    x4 = x02[:, :, :, 1::2] # 奇行奇列
    x_LL = x1 + x2 + x3 + x4
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4

    return x_LL, x_HL, x_LH, x_HH # [B, C, H/2, W/2]

def iwt_init(x):
    # x 格式：[B, 4*C, H/2, W/2]
    r = 2
    in_batch, in_channel, in_height, in_width = x.size()
    out_batch, out_channel, out_height, out_width = in_batch,int(in_channel/(r**2)), r * in_height, r * in_width
    x1 = x[:, :out_channel, :, :] / 2
    x2 = x[:,out_channel:out_channel * 2, :, :] / 2
    x3 = x[:,out_channel * 2:out_channel * 3, :, :] / 2
    x4 = x[:,out_channel * 3:out_channel * 4, :, :] / 2

    h = torch.zeros([out_batch, out_channel, out_height,
                     out_width]).float().to(x.device)

    h[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
    h[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
    h[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
    h[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4

    return h

class DWT(nn.Module):
    def __init__(self):
        super(DWT, self).__init__()
        self.requires_grad = False  

    def forward(self, x):
        return dwt_init(x)


class IWT(nn.Module):
    def __init__(self):
        super(IWT, self).__init__()
        self.requires_grad = False

    def forward(self, x):
        return iwt_init(x)

# Layer Norm
class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x
        
class LayerNormFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        N, C, H, W = x.size()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        y = weight.view(1, C, 1, 1) * y + bias.view(1, C, 1, 1)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps

        N, C, H, W = grad_output.size()
        y, var, weight = ctx.saved_variables
        g = grad_output * weight.view(1, C, 1, 1)
        mean_g = g.mean(dim=1, keepdim=True)

        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = 1. / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        return gx, (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0), grad_output.sum(dim=3).sum(dim=2).sum(
            dim=0), None


class LayerNorm2d(nn.Module):

    def __init__(self, channels, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.register_parameter('weight', nn.Parameter(torch.ones(channels)))
        self.register_parameter('bias', nn.Parameter(torch.zeros(channels)))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)

    # input:[B,C,H,W],output:[B,H,W,C]
#   trainable_params:
class SSM2D_MB(nn.Module):

    def __init__(
            self,
            d_model,
            d_state=16,
            expand=2.,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj
        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs
        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)
        self.selective_scan = selective_scan_fn
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)

        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor):
        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)
        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        # [B,expand*C,H,W]
        if not x.is_cuda:
            raise RuntimeError(
                "SSM2D_MB requires CUDA input because mamba_ssm.selective_scan_fn does not provide a CPU kernel."
            )
        B, C, H, W = x.shape
        y1, y2, y3, y4 = self.forward_core(x)
        assert y1.dtype == torch.float32
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1) # [B,H,W,expand*C]
        return y
    
class MB(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            expand=2.,
            dropout=0.,
            bias=False,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.out_norm1 = nn.LayerNorm(self.d_inner)
        # self.out_norm2 = nn.LayerNorm(self.d_inner)
        # self.out_norm3 = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

        # self.pooling = nn.MaxPool2d(kernel_size=(2, 2))
        # self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.ca1 = nn.Sequential(
            nn.Conv2d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                groups=self.d_inner,
                bias=True,
                kernel_size=3,
                padding=(3 - 1) // 2, ),
            nn.SiLU())
        # self.ca2 = nn.Sequential(
        #     nn.Conv2d(
        #         in_channels=self.d_inner,
        #         out_channels=self.d_inner,
        #         groups=self.d_inner,
        #         bias=True,
        #         kernel_size=3,
        #         padding=(3 - 1) // 2, ),
        #     nn.SiLU())
        # self.ca3 = nn.Sequential(
        #     nn.Conv2d(
        #         in_channels=self.d_inner,
        #         out_channels=self.d_inner,
        #         groups=self.d_inner,
        #         bias=True,
        #         kernel_size=3,
        #         padding=(3 - 1) // 2, ),
        #     nn.SiLU())
        self.ssm1 = SSM2D_MB(d_model=self.d_model, d_state=self.d_state, expand=self.expand,
                             **kwargs)
        # self.ssm2 = SSM2D_MB(d_model=self.d_model, d_state=self.d_state, expand=self.expand,
        #                      **kwargs)
        # self.ssm3 = SSM2D_MB(d_model=self.d_model, d_state=self.d_state, expand=self.expand,
        #                      **kwargs)
        
        # self.conv1 = nn.Conv2d(
        #         in_channels=self.d_inner*2,
        #         out_channels=self.d_inner,
        #         bias=True,
        #         kernel_size=3,
        #         padding=(3 - 1) // 2, )
        # self.conv2 = nn.Conv2d(
        #         in_channels=self.d_inner*2,
        #         out_channels=self.d_inner,
        #         bias=True,
        #         kernel_size=3,
        #         padding=(3 - 1) // 2, )
    
    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.ca1(x)
        #x2 = self.pooling(x)
        y1 = self.ssm1(x)
        y1 = self.out_norm1(y1)
        y = y1 * F.silu(z)

        # x2 = self.ca2(x2)
        # x3 = self.pooling(x2)
        # y2 = self.ssm2(x2)
        # y2 = self.out_norm2(y2)

        # x3 = self.ca3(x3)
        # y3 = self.ssm3(x3)
        # y3 = self.out_norm3(y3)

        # y3 = y3.permute(0, 3, 1, 2).contiguous()
        # y3 = self.up(y3)
        # y2 = y2.permute(0, 3, 1, 2).contiguous()
        # y2 = self.conv1(torch.cat([y2, y3],dim = 1))
        # y2 = self.up(y2)
        # y1 = y1.permute(0, 3, 1, 2).contiguous()
        # y = self.conv2(torch.cat([y1, y2],dim = 1))
        # y = y.permute(0, 2, 3, 1).contiguous()

        # y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out

class AB(nn.Module):
    def __init__(self, num_feat):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=num_feat, out_channels=num_feat, kernel_size=3, padding=1),
            nn.SiLU()
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp1 = nn.Sequential(
            nn.Conv2d(in_channels=num_feat, out_channels=num_feat, kernel_size=1, padding=0),
            nn.SiLU()
        )
        self.mlp2 = nn.Sequential(
            nn.Conv2d(in_channels=num_feat, out_channels=num_feat, kernel_size=1, padding=0),
            nn.SiLU()
        )
        self.mlp3 = nn.Sequential(
            nn.Conv2d(in_channels=num_feat, out_channels=num_feat, kernel_size=1, padding=0),
            nn.SiLU()
        )
        self.mlp4 = nn.Sequential(
            nn.Conv2d(in_channels=num_feat, out_channels=num_feat, kernel_size=1, padding=0),
            nn.SiLU()
        )

        self.ca = nn.Sequential(
            nn.Conv2d(in_channels=num_feat, out_channels=num_feat, kernel_size=1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, x):  # 输入 BHWC 输出 BHWC
        x = x.permute(0, 3, 1, 2).contiguous()
        B, C, H, W = x.shape
        x = self.conv(x)
        avg_out = self.mlp1(self.avg_pool(x))
        max_out = self.mlp2(self.max_pool(x))
        min_out = self.mlp3(torch.amin(x, dim=[2,3], keepdim=True))  # [B,C,1,1]
        sum_out = self.mlp4(torch.sum(x, dim=[2,3], keepdim=True))  # [B,C,1,1]

        y = self.ca(avg_out + max_out + min_out + sum_out)
        z = y * x
        z = z.permute(0, 2, 3, 1).contiguous()
        return z

class LFEB(nn.Module):
    def __init__(
            self,
            hidden_dim: int = 0,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
            mlp_ratio: float = 2.,
            **kwargs,
    ):
        super().__init__()
        self.ln = norm_layer(hidden_dim)
        self.mamba = MB(d_model=hidden_dim, d_state=d_state, expand=mlp_ratio, dropout=attn_drop_rate,
                        **kwargs)
        self.drop_path = DropPath(drop_path)
        self.attention = AB(hidden_dim)
        # self.frequency = FB(hidden_dim)

    def forward(self, input):
        B, H, W, C = input.shape
        x = self.ln(input)
        x = self.drop_path(self.mamba(x)) + self.attention(x) + x#B, H, W, C
        # x = x.view(B, -1, C).contiguous()
        return x


class LFF(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            expand=2.,
            dropout=0.,
            bias=False,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)

        self.out_norm1 = nn.LayerNorm(self.d_model)
        self.out_norm2 = nn.LayerNorm(self.d_model)

        self.in_proj1 = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
        self.ca1 = nn.Sequential(
            nn.Conv2d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                groups=self.d_inner,
                bias=True,
                kernel_size=3,
                padding=(3 - 1) // 2, ),
            nn.SiLU())
        self.ssm1 = SSM2D_MB(d_model=self.d_model, d_state=self.d_state, expand=self.expand,
                             **kwargs)
        self.out_norm11 = nn.LayerNorm(self.d_inner)
           
        self.in_proj2 = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
        self.ca2 = nn.Sequential(
            nn.Conv2d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                groups=self.d_inner,
                bias=True,
                kernel_size=3,
                padding=(3 - 1) // 2, ),
            nn.SiLU())
        self.ssm2 = SSM2D_MB(d_model=self.d_model, d_state=self.d_state, expand=self.expand,
                             **kwargs)
        self.out_norm21 = nn.LayerNorm(self.d_inner)
        

        self.in_proj_mid = nn.Linear(self.d_inner, self.d_inner*2, bias=bias, **factory_kwargs)
        self.ca_mid = nn.Sequential(
            nn.Conv2d(
                in_channels=self.d_inner*2,
                out_channels=self.d_inner*2,
                groups=self.d_inner*2,
                bias=True,
                kernel_size=3,
                padding=(3 - 1) // 2, ),
            nn.SiLU())
        self.ca_mid1 = nn.Sequential(
            nn.Conv2d(
                in_channels=self.d_inner*2,
                out_channels=self.d_inner*2,
                bias=True,
                kernel_size=1, ),
            nn.Sigmoid())
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None
        
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.skip_scale1= nn.Parameter(torch.ones(d_model))
        self.skip_scale2= nn.Parameter(torch.ones(d_model))

    def forward(self, ir: torch.Tensor,vi: torch.Tensor, **kwargs):
        # ir,vi:B H W C
        B, H, W, C = ir.shape
        x = self.out_norm1(ir)
        y = self.out_norm2(vi)
        mid = torch.cat([x,y],dim = 3) #B H W 2C

        x = self.in_proj1(x)
        x = x.permute(0, 3, 1, 2).contiguous() #B 2C H W
        x = self.ca1(x) #B 2C H W
        x = self.ssm1(x) #B H W 2C
        x = self.out_norm11(x) #B H W 2C

        y = self.in_proj2(y)
        y = y.permute(0, 3, 1, 2).contiguous()
        y = self.ca2(y)
        y = self.ssm2(y)
        y = self.out_norm21(y)

        mid = self.in_proj_mid(mid)
        mid = mid.permute(0, 3, 1, 2).contiguous() #B 4C H W
        mid = self.ca_mid(mid)
        mid = self.ca_mid1(mid)
        mid = mid.permute(0, 2, 3, 1).contiguous() #B H W 4C
        m_x, m_y = mid.chunk(2, dim=-1)

        fuse = x * m_x + y * m_y
        fuse = self.out_proj(fuse)
        fuse = fuse + ir*self.skip_scale1 + vi*self.skip_scale2
        return fuse #B H W C

def batched_index_select(input, dim, index):
    #candidate_maps: (B, C/3, H*W)
    #index: B,  C
    for ii in range(1, len(input.shape)):
        if ii != dim:
            index = index.unsqueeze(ii)#index: B, C, 1
    expanse = list(input.shape)
    expanse[0] = -1
    expanse[dim] = -1#[-1,-1 H*W]
    index = index.expand(expanse)#index: B, C, H*W
    return torch.gather(input, dim, index)

def neirest_neighbores(input_maps, candidate_maps, distances, num_matches):
    """
    input_maps: (B, C, H*W)
    candidate_maps: (B, C/3, H*W)
    distances: (B, C, C/3)
    # filtered_candidate_maps → **[B, num_matches, H*W]**
    """
    batch_size = input_maps.size(0) # B

    if num_matches is None or num_matches == -1:
        num_matches = input_maps.size(1) # C

    topk_values, topk_indices = distances.topk(k=1, largest=False) # B, C, 1

    topk_values = topk_values.squeeze(-1) # B, C
    topk_indices = topk_indices.squeeze(-1) # B, C


    sorted_values, sorted_values_indices = torch.sort(topk_values, dim=1)
    sorted_indices, sorted_indices_indices = torch.sort(sorted_values_indices, dim=1)

    mask = torch.stack(
        [
            torch.where(sorted_indices_indices[i] < num_matches, True, False)# 1, C
            for i in range(batch_size)
        ]
    )# B,  C

    topk_indices_selected = topk_indices.masked_select(mask)
    topk_indices_selected = topk_indices_selected.reshape(batch_size, num_matches)# B,  C
    # indices = (
    #     torch.arange(0, topk_values.size(1))
    #     .unsqueeze(0)
    #     .repeat(batch_size, 1)
    #     .to(topk_values.device)
    # )
    # indices_selected = indices.masked_select(mask)
    # indices_selected = indices_selected.reshape(batch_size, num_matches)
    # filtered_input_maps = batched_index_select(input_maps, 1, indices_selected)
    filtered_candidate_maps = batched_index_select(
        candidate_maps, 1, topk_indices_selected
    )

    # return filtered_input_maps, filtered_candidate_maps
    return filtered_candidate_maps

def neirest_neighbores_on_l2(input_maps, candidate_maps, num_matches):
    """
    input_maps: (B, C, H*W)
    candidate_maps: (B, C/3, H*W)
    """
    distances = torch.cdist(input_maps, candidate_maps) # B,C,C/3
    # num_matches=32
    return neirest_neighbores(input_maps, candidate_maps, distances, num_matches)


class Matching(nn.Module):
    def __init__(self, dim=32, match_factor=1):
        super(Matching, self).__init__()
        self.num_matching = int(dim/match_factor)
    def forward(self, x, perception):
        b, c, h, w = x.size()
        x = x.flatten(2, 3) #b, c, h*w
        perception = perception.flatten(2, 3) #b, c/3, h*w
        # print('x, perception1', x.size(), perception.size())
        filtered_candidate_maps = neirest_neighbores_on_l2(x, perception, self.num_matching)
        # filtered_input_maps = filtered_input_maps.reshape(b, self.num_matching, h, w)
        filtered_candidate_maps = filtered_candidate_maps.reshape(b, self.num_matching, h, w)
        return filtered_candidate_maps

class PAConv(nn.Module):

    def __init__(self, nf, k_size=3):
        super(PAConv, self).__init__()
        self.k2 = nn.Conv2d(nf, nf, 1)  # 1x1 convolution nf->nf
        self.sigmoid = nn.Sigmoid()
        self.k3 = nn.Conv2d(nf, nf, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)  # 3x3 convolution
        self.k4 = nn.Conv2d(nf, nf//4*3, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)  # 3x3 convolution

    def forward(self, x):

        y = self.k2(x)
        y = self.sigmoid(y)

        out = torch.mul(self.k3(x), y)
        out = self.k4(out)

        return out

class Matching_transformation(nn.Module):
    def __init__(self, dim=32, match_factor=1, ffn_expansion_factor=1, bias=True):
        super(Matching_transformation, self).__init__()
        self.num_matching = int(dim / match_factor)
        self.channel = dim
        hidden_features = int(self.channel * ffn_expansion_factor)
        #self.matching = Matching(dim=dim, match_factor=match_factor)
        # self.matching = Matching(dim=dim)

        self.paconv =  PAConv(dim//3*4)

    def forward(self, x, perception):
        #filtered_candidate_maps = self.matching(x, perception)
        # conv11 = self.conv11(concat)
        concat = torch.cat([x, perception], dim=1)
        out = self.paconv(concat)

        return out

class CMTAttention(nn.Module):
    def __init__(self, dim, num_heads, match_factor=4,ffn_expansion_factor=1,scale_factor=8, bias=True, attention_matching=True):
        super(CMTAttention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.matching = attention_matching
        if self.matching is True:
            self.matching_transformation = Matching_transformation(dim=dim,
                                                                   match_factor=match_factor,
                                                                   ffn_expansion_factor=ffn_expansion_factor,
                                                                   bias=bias)

    def forward(self, x, perception):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        # perception = self.LayerNorm(perception)
        if self.matching is True:
            q = self.matching_transformation(q, perception)
        else:
            q = q
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out

class FeedForward(nn.Module):
    def __init__(self, dim=32, match_factor=4, ffn_expansion_factor=1, bias=True, ffn_matching=True):
        super(FeedForward, self).__init__()
        self.num_matching = int(dim/match_factor)
        self.channel = dim
        self.matching = ffn_matching
        hidden_features = int(self.channel * ffn_expansion_factor)

        self.project_in = nn.Sequential(
            nn.Conv2d(self.channel, hidden_features, 1, bias=bias),
            nn.Conv2d(hidden_features, self.channel, kernel_size=3, stride=1, padding=1, groups=self.channel, bias=bias)
        )
        if self.matching is True:
            self.matching_transformation = Matching_transformation(dim=dim,
                                                                   match_factor=match_factor,
                                                                   ffn_expansion_factor=ffn_expansion_factor,
                                                                   bias=bias)

        self.project_out = nn.Sequential(
            nn.Conv2d(self.channel, hidden_features, kernel_size=3, stride=1, padding=1, groups=self.channel, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_features, self.channel, 1, bias=bias))

    def forward(self, x, perception):
        #x b c h w
        #perception b c/3 h w
        project_in = self.project_in(x)
        if perception is not None:
            out = self.matching_transformation(project_in, perception)
        else:
            out = project_in
        project_out = self.project_out(out)
        return project_out

class FeedForward_Restormer(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=1, bias=True):
        super(FeedForward_Restormer, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

class HFF(nn.Module):
    def __init__(self, dim=48, num_heads=1, match_factor=4, ffn_expansion_factor=1, bias=True, attention_matching=True, ffn_matching=True, ffn_restormer=False):
        super(HFF, self).__init__()
        self.dim =dim
        self.norm1 = LayerNorm2d(dim*3)
        self.attn = CMTAttention(dim=dim*3,
                              num_heads=num_heads,
                              match_factor=match_factor,
                              ffn_expansion_factor=ffn_expansion_factor,
                              bias=bias,
                              attention_matching=attention_matching)
        self.norm2 = LayerNorm2d(dim*3)
        self.ffn_restormer = ffn_restormer
        if self.ffn_restormer is False:
            self.ffn = FeedForward(dim=dim*3,
                                   match_factor=match_factor,
                                   ffn_expansion_factor=ffn_expansion_factor,
                                   bias=bias,
                                   ffn_matching=ffn_matching)
        else:
            self.ffn = FeedForward_Restormer(dim=dim*3,
                                             ffn_expansion_factor=ffn_expansion_factor,
                                             bias=bias)
        self.LayerNorm = LayerNorm2d(dim)

    def forward(self, hf_fused, perception):
        #hf_fused:B 3C H W
        perception = self.LayerNorm(perception)

        hf_fused = hf_fused + self.attn(self.norm1(hf_fused), perception)

        if self.ffn_restormer is False:
            hf_fused = hf_fused + self.ffn(self.norm2(hf_fused), perception)

        else:
            hf_fused = hf_fused + self.ffn(self.norm2(hf_fused))

        return hf_fused

# class SKFF(nn.Module):
#     def __init__(self, in_channels, height=3, reduction=8,bias=False):
#         super(SKFF, self).__init__()
        
#         self.height = height
#         d = max(int(in_channels/reduction),4)
        
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.conv_du = nn.Sequential(nn.Conv2d(in_channels, d, 1, padding=0, bias=bias), nn.PReLU())

#         self.fcs = nn.ModuleList([])
#         for i in range(self.height):
#             self.fcs.append(nn.Conv2d(d, in_channels, kernel_size=1, stride=1,bias=bias))
        
#         self.softmax = nn.Softmax(dim=1)

#     def forward(self, inp_feats):
#         #inp_feats：[x₀, x₁, x₂]; x₀: [B, C, H, W]
#         batch_size = inp_feats[0].shape[0]
#         n_feats =  inp_feats[0].shape[1]
        

#         inp_feats = torch.cat(inp_feats, dim=1)
#         inp_feats = inp_feats.view(batch_size, self.height, n_feats, inp_feats.shape[2], inp_feats.shape[3])
        
#         feats_U = torch.sum(inp_feats, dim=1)
#         feats_S = self.avg_pool(feats_U)
#         feats_Z = self.conv_du(feats_S)

#         attention_vectors = [fc(feats_Z) for fc in self.fcs]
#         attention_vectors = torch.cat(attention_vectors, dim=1)
#         attention_vectors = attention_vectors.view(batch_size, self.height, n_feats, 1, 1)
#         # stx()
#         attention_vectors = self.softmax(attention_vectors)
        
#         feats_V = torch.sum(inp_feats*attention_vectors, dim=1)
        
#         return feats_V

class SKFF(nn.Module):
    def __init__(self, in_channels, reduction=8, bias=False):
        super(SKFF, self).__init__()
        self.height = 2
        d = max(int(in_channels / reduction), 4)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(in_channels, d, 1, padding=0, bias=bias),
            nn.PReLU()
        )

        self.fcs = nn.ModuleList([])
        for _ in range(self.height):
            self.fcs.append(nn.Conv2d(d, in_channels, kernel_size=1, stride=1, bias=bias))

        self.softmax = nn.Softmax(dim=1)

    def forward(self, x_h, y_h):
        """
        x_h:  [B,3C,H,W]
        y_h:  [B,3C,H,W]
        return: f_h: [B,3C,H,W]
        """
        batch_size, n_feats, H, W = x_h.shape
        feat_list = [x_h, y_h]
        inp_feats = torch.cat(feat_list, dim=1) #[B,6C,H,W]
        inp_feats = inp_feats.view(batch_size, self.height, n_feats, H, W)

        feats_U = torch.sum(inp_feats, dim=1) #[B,3C,H,W]
        feats_S = self.avg_pool(feats_U) #[B,3C,1,1]
        feats_Z = self.conv_du(feats_S) #[B,d,1,1]

        attention_vectors = [fc(feats_Z) for fc in self.fcs] ##[B,3C,1,1]*2
        attention_vectors = torch.cat(attention_vectors, dim=1)#[B,6C,1,1]
        attention_vectors = attention_vectors.view(batch_size, self.height, n_feats, 1, 1)#[B,2,3C,1,1]
        attention_vectors = self.softmax(attention_vectors)

        f_h = torch.sum(inp_feats * attention_vectors, dim=1)
        return f_h


class DownFRG(nn.Module):
    def __init__(self, dim, n_l_blocks=1, n_h_blocks=1, expand=2):
        super().__init__()
        self.dwt = DWT()
        self.l_conv1 = nn.Conv2d(dim*2, dim, 3, 1, 1)
        self.l_conv2 = nn.Conv2d(dim*2, dim, 3, 1, 1)
        self.l_blk1 = nn.Sequential(*[LFEB(
                hidden_dim=dim,
                norm_layer=nn.LayerNorm,
                d_state=16,
            ) for _ in range(n_l_blocks)])
        self.l_blk2 = nn.Sequential(*[LFEB(
                hidden_dim=dim,
                norm_layer=nn.LayerNorm,
                d_state=16,
            ) for _ in range(n_l_blocks)])

        self.lffl = LFF(dim, expand=expand)

        self.h_fusion = SKFF(dim*3, reduction=8)
        self.h_blk = nn.Sequential(*[HFF(dim, match_factor=1, ffn_expansion_factor=1) for _ in range(n_h_blocks)])
    
    def forward(self,ir ,vi ,ir_down ,vi_down):

        x_LL, x_HL, x_LH, x_HH = self.dwt(ir) #b,c,h,w
        y_LL, y_HL, y_LH, y_HH = self.dwt(vi)

        x_LL = self.l_conv1(torch.cat([x_LL, ir_down], dim=1))
        y_LL = self.l_conv2(torch.cat([y_LL, vi_down], dim=1))
        x_state = x_LL.permute(0, 2, 3, 1).contiguous()
        y_state = y_LL.permute(0, 2, 3, 1).contiguous()

        for l_layer in self.l_blk1:
            x_state = l_layer(x_state)
        for l_layer in self.l_blk2:
            y_state = l_layer(y_state)
        f_state = self.lffl(x_state,y_state)

        x_LL = x_state.permute(0, 3, 1, 2).contiguous()
        y_LL = y_state.permute(0, 3, 1, 2).contiguous()
        f_l = f_state.permute(0, 3, 1, 2).contiguous() #B, C, H, W

        x_h = torch.cat([x_HL, x_LH, x_HH], dim=1) #b,3c,h,w
        y_h = torch.cat([y_HL, y_LH, y_HH], dim=1) #b,3c,h,w

        f_h = self.h_fusion(x_h , y_h) ##b,3c,h,w

        for h_layer in self.h_blk:
                f_h = h_layer(f_h, f_l)
        
        return x_LL, y_LL, f_l, f_h
    
class upFRG(nn.Module):
    def __init__(self, dim, n_l_blocks=1, n_h_blocks=1, expand=2):
        super().__init__()
        self.iwt = IWT()
        self.l_blk = nn.Sequential(*[LFEB(
                hidden_dim=dim,
                norm_layer=nn.LayerNorm,
                d_state=16,
            ) for _ in range(n_l_blocks)])
        self.h_blk = nn.Sequential(*[HFF(
            dim, match_factor=1, 
            ffn_expansion_factor=1) for _ in range(n_h_blocks)])
    
    def forward(self, x_l, x_h):
        b, c, h, w = x_l.shape
        #x_h : b c h w

        x_l = x_l.permute(0, 2, 3, 1).contiguous()
        for l_layer in self.l_blk:
            x_l = l_layer(x_l)
        x_l = x_l.permute(0, 3, 1, 2).contiguous()
        for h_layer in self.h_blk:
                x_h = h_layer(x_h, x_l)
        x_l = self.iwt(torch.cat([x_l, x_h], dim=1))

        return x_l


class UNet(nn.Module):
    def __init__(self, in_chn=1, wf=16, n_l_blocks=[1,1,2], n_h_blocks=[1,1,1], ffn_scale=2):
        super(UNet, self).__init__()
        self.ps_down11 = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d((2**2) * in_chn, wf, 1, 1, 0)
        )
        self.ps_down12 = nn.Sequential(
            nn.PixelUnshuffle(4),
            nn.Conv2d((4**2) * in_chn, wf, 1, 1, 0)
        )
        self.ps_down13 = nn.Sequential(
            nn.PixelUnshuffle(8),
            nn.Conv2d((8**2) * in_chn, wf, 1, 1, 0)
        )
        self.conv_01 = nn.Conv2d(in_chn, wf, 3, 1, 1)

        self.ps_down21 = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d((2**2) * in_chn, wf, 1, 1, 0)
        )
        self.ps_down22 = nn.Sequential(
            nn.PixelUnshuffle(4),
            nn.Conv2d((4**2) * in_chn, wf, 1, 1, 0)
        )
        self.ps_down23 = nn.Sequential(
            nn.PixelUnshuffle(8),
            nn.Conv2d((8**2) * in_chn, wf, 1, 1, 0)
        )
        self.conv_02 = nn.Conv2d(in_chn, wf, 3, 1, 1)

        self.conv_03 = nn.Conv2d(wf*2, wf, 3, 1, 1)
        self.conv_04 = nn.Conv2d(wf*2, wf, 3, 1, 1)

        # encoder of UNet-64
        prev_channels = 0
        self.down_group1 = DownFRG(wf, n_l_blocks=n_l_blocks[0], n_h_blocks=n_h_blocks[0], expand=ffn_scale)
        self.down_group2 = DownFRG(wf, n_l_blocks=n_l_blocks[1], n_h_blocks=n_h_blocks[1], expand=ffn_scale)
        self.down_group3 = DownFRG(wf, n_l_blocks=n_l_blocks[2], n_h_blocks=n_h_blocks[2], expand=ffn_scale)

        # decoder of UNet-64
        self.up_group3 = upFRG(wf, n_l_blocks=n_l_blocks[2], n_h_blocks=n_h_blocks[2], expand=ffn_scale)
        self.up_group2 = upFRG(wf, n_l_blocks=n_l_blocks[1], n_h_blocks=n_h_blocks[1], expand=ffn_scale)
        self.up_group1 = upFRG(wf, n_l_blocks=n_l_blocks[0], n_h_blocks=n_h_blocks[0], expand=ffn_scale)

        self.last = nn.Conv2d(wf, in_chn, kernel_size=3, stride=1, padding=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, ir, vi, inp_img = None):
        img1 = ir # b,1,h,w
        img_down11 = self.ps_down11(ir) #b,16,h/2,w/2
        img_down12 = self.ps_down12(ir) #b,16,h/4,w/4
        img_down13 = self.ps_down13(ir) #b,16,h/8,w/8

        img2 = vi
        img_down21 = self.ps_down21(vi) #b,16,h/2,w/2
        img_down22 = self.ps_down22(vi) #b,16,h/4,w/4
        img_down23 = self.ps_down23(vi) #b,16,h/8,w/8

        ##### shallow conv #####
        x1 = self.conv_01(img1) #b,16,h,w
        y1 = self.conv_02(img2)
        ######## UNet-64 ########
        # Down-path (Encoder)
        x_l ,y_l ,f_l1, f_H1 = self.down_group1(x1 ,y1 ,img_down11 ,img_down21)
        x_l ,y_l ,f_l2, f_H2 = self.down_group2(x_l ,y_l ,img_down12 ,img_down22)
        x_l ,y_l ,f_l3, f_H3 = self.down_group3(x_l ,y_l ,img_down13 ,img_down23)

        # Up-path (Decoder)
        f_l = self.up_group3(f_l3, f_H3)
        f_l = self.conv_03(torch.cat([f_l,f_l2],dim=1))
        f_l = self.up_group2(f_l, f_H2)
        f_l = self.conv_04(torch.cat([f_l,f_l1],dim=1))
        f_l = self.up_group1(f_l, f_H1)

        ##### Reconstruct #####
        # out_1 = self.last(f_l) + img2
        if inp_img is not None:
            out = self.last(f_l) + inp_img
        else:
            out = self.last(f_l)


        return self.sigmoid(out)
