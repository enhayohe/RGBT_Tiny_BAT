import torch
from torch import nn
import timm
import math


'''
def forward_block(self, x):
    x = x + self.drop_path(self.attn(self.norm1(x))) + self.drop_path(self.adapter_attn(self.norm1(x))) * self.s
    x = x + self.drop_path(self.mlp(self.norm2(x))) + self.drop_path(self.adapter_mlp(self.norm2(x))) * self.s
    return x


def forward_block_attn(self, x):
    x = x + self.drop_path(self.attn(self.norm1(x))) + self.drop_path(self.adapter_attn(self.norm1(x))) * self.s
    x = x + self.drop_path(self.mlp(self.norm2(x)))
    return x
'''


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


# ===== ORIG_BI_DIRECT_ADAPTER_START (for manual recovery if needed) =====
# class Bi_direct_adapter(nn.Module):
#     def __init__(self, dim=8, xavier_init=False):
#         super().__init__()
#
#         self.adapter_down = nn.Linear(768, dim)
#         self.adapter_up = nn.Linear(dim, 768)
#         self.adapter_mid = nn.Linear(dim, dim)
#
#         #nn.init.xavier_uniform_(self.adapter_down.weight)
#         nn.init.zeros_(self.adapter_mid.bias)
#         nn.init.zeros_(self.adapter_mid.weight)
#         nn.init.zeros_(self.adapter_down.weight)
#         nn.init.zeros_(self.adapter_down.bias)
#         nn.init.zeros_(self.adapter_up.weight)
#         nn.init.zeros_(self.adapter_up.bias)
#
#         #self.act = QuickGELU()
#         self.dropout = nn.Dropout(0.1)
#         self.dim = dim
#
#     def forward(self, x):
#         B, N, C = x.shape
#         x_down = self.adapter_down(x)
#         #x_down = self.act(x_down)
#         x_down = self.adapter_mid(x_down)
#         #x_down = self.act(x_down)
#         x_down = self.dropout(x_down)
#         x_up = self.adapter_up(x_down)
#         #print("return adap x", x_up.size())
#         return x_up
# ===== ORIG_BI_DIRECT_ADAPTER_END =====


class Bi_direct_adapter(nn.Module):
    def __init__(self, dim=8, xavier_init=False):
        super().__init__()

        self.adapter_down = nn.Linear(768, dim)
        self.adapter_up = nn.Linear(dim, 768)
        self.adapter_mid = nn.Linear(dim, dim)

        # Local convolution branch (depthwise + pointwise) for token neighborhood modeling.
        self.adapter_dw = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.adapter_pw = nn.Conv1d(dim, dim, kernel_size=1)

        # Competitive gate for linear/conv branches. Softmax keeps their weights summing to 1.
        self.gate_logits = nn.Parameter(torch.zeros(2, dtype=torch.float32))

        # Keep adapter output close to zero at init, but avoid full zero-lock in the branch.
        nn.init.xavier_uniform_(self.adapter_down.weight)
        nn.init.zeros_(self.adapter_down.bias)
        nn.init.zeros_(self.adapter_mid.weight)
        nn.init.zeros_(self.adapter_mid.bias)

        # Depthwise conv as token-wise identity (kernel center = 1 for each channel).
        nn.init.zeros_(self.adapter_dw.weight)
        with torch.no_grad():
            self.adapter_dw.weight[:, 0, 1] = 1.0
        nn.init.zeros_(self.adapter_dw.bias)

        # Pointwise conv starts from channel identity.
        nn.init.zeros_(self.adapter_pw.weight)
        with torch.no_grad():
            self.adapter_pw.weight[:, :, 0] += torch.eye(dim, dtype=torch.float32)
        nn.init.zeros_(self.adapter_pw.bias)

        nn.init.zeros_(self.adapter_up.weight)
        nn.init.zeros_(self.adapter_up.bias)

        self.dropout = nn.Dropout(0.1)
        self.dim = dim

    def _run_conv_branch(self, x_branch):
        # x_branch: (B, N, r)
        if x_branch.numel() == 0:
            return x_branch
        x_seq = x_branch.transpose(1, 2)          # (B, r, N)
        x_seq = self.adapter_dw(x_seq)
        x_seq = self.adapter_pw(x_seq)
        return x_seq.transpose(1, 2)              # (B, N, r)

    def _forward_local(self, x_down, lens_t=None):
        # Keep 1D conv while preventing kernels from crossing template/search boundary.
        B, N, _ = x_down.shape
        if lens_t is None:
            return self._run_conv_branch(x_down)

        lens_t = int(lens_t)
        if lens_t <= 0 or lens_t >= N:
            return self._run_conv_branch(x_down)

        x_t = x_down[:, :lens_t, :]
        x_s = x_down[:, lens_t:, :]
        y_t = self._run_conv_branch(x_t)
        y_s = self._run_conv_branch(x_s)
        return torch.cat([y_t, y_s], dim=1)

    def get_gate_alphas(self, epoch=None, gate_warmup_epochs=0):
        if epoch is not None and gate_warmup_epochs > 0 and int(epoch) < int(gate_warmup_epochs):
            return torch.full((2,), 0.5, dtype=self.gate_logits.dtype, device=self.gate_logits.device)
        return torch.softmax(self.gate_logits, dim=0)

    def get_gate_regularization(self):
        alpha = torch.softmax(self.gate_logits, dim=0)
        entropy = -(alpha * torch.log(alpha + 1e-12)).sum()
        entropy_norm = entropy / math.log(2.0)
        # Minimize this penalty to discourage one-branch collapse.
        return 1.0 - entropy_norm

    def forward(self, x, lens_t=None, epoch=None, gate_warmup_epochs=0):
        # x: (B, N, C)
        x_down = self.adapter_down(x)              # (B, N, r)

        # Global linear branch (restores original adapter path).
        x_linear = self.adapter_mid(x_down)        # (B, N, r)

        # Local convolution branch with template/search boundary isolation.
        x_local = self._forward_local(x_down, lens_t=lens_t)

        alpha = self.get_gate_alphas(epoch=epoch, gate_warmup_epochs=gate_warmup_epochs)
        x_fused = alpha[0] * x_linear + alpha[1] * x_local
        x_fused = self.dropout(x_fused)
        x_up = self.adapter_up(x_fused)            # (B, N, C)
        return x_up

"""


class Convpass(nn.Module):
    def __init__(self, dim=8, xavier_init=False):
        super().__init__()

        self.adapter_conv = nn.Conv2d(dim, dim, 3, 1, 1)
        if xavier_init:
            nn.init.xavier_uniform_(self.adapter_conv.weight)
        else:
            nn.init.zeros_(self.adapter_conv.weight)
            self.adapter_conv.weight.data[:, :, 1, 1] += torch.eye(8, dtype=torch.float)
        nn.init.zeros_(self.adapter_conv.bias)

        self.adapter_down = nn.Linear(768, dim)  # equivalent to 1 * 1 Conv
        self.adapter_up = nn.Linear(dim, 768)  # equivalent to 1 * 1 Conv
        nn.init.xavier_uniform_(self.adapter_down.weight)
        nn.init.zeros_(self.adapter_down.bias)
        nn.init.zeros_(self.adapter_up.weight)
        nn.init.zeros_(self.adapter_up.bias)

        self.act = QuickGELU()
        self.dropout = nn.Dropout(0.1)
        self.dim = dim

    def forward(self, x):
        B, N, C = x.shape
        #print(x.shape)
        x_down = self.adapter_down(x)  # equivalent to 1 * 1 Conv
        x_down = self.act(x_down)

        #print(x_down.shape)

        x_patch = x_down[:, 64:].reshape(B, 16, 16, self.dim).permute(0, 3, 1, 2)   ############
        x_patch = self.adapter_conv(x_patch)
        x_patch = x_patch.permute(0, 2, 3, 1).reshape(B, 16 * 16, self.dim)


        #x_down = torch.cat([x_cls, x_patch], dim=1)

        x_down = self.act(x_down)
        x_down = self.dropout(x_down)
        x_up = self.adapter_up(x_down)  # equivalent to 1 * 1 Conv

        return x_up
"""