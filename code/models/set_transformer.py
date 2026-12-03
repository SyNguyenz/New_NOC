"""set_transformer.py — the final model (`nf`), the code that produced the paper's runs.

Token (8 fields) -> marker embedding + one linear+ReLU per other field -> 128
  -> 2 ISAB blocks (Lee et al. 2019) over all peaks
  -> attribution head (45 donors + background)
  -> one learned slot per panel donor, refined by ONE attribution-weighted gated pass
  -> LayerNorm + Linear: logit per donor; p = sigmoid(logit); count = round(sum p).

Trained parameters: 839,856.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class PeriodicNumEmbedding(nn.Module):
    """Each standardized scalar x_j -> [sin(2pi c_j x_j), cos(2pi c_j x_j)] with learnable"""

    def __init__(self, n_num: int, d_emb: int = 8, n_freq: int = 8, sigma: float = 1.0):
        super().__init__()
        self.n_num = n_num
        self.d_emb = d_emb
        self.n_freq = n_freq
        self.coeffs = nn.Parameter(torch.randn(n_num, n_freq) * sigma)
        self.weight = nn.Parameter(torch.empty(n_num, 2 * n_freq, d_emb))
        self.bias = nn.Parameter(torch.zeros(n_num, d_emb))
        nn.init.trunc_normal_(self.weight, std=1.0 / math.sqrt(2 * n_freq))
        self.act = nn.ReLU(inplace=True)

    @property
    def out_dim(self) -> int:
        return self.n_num * self.d_emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = x.unsqueeze(-1) * self.weight[:, 0] + self.bias
        emb = self.act(emb)
        return emb.flatten(-2)


class SetNorm(nn.Module):
    """Standardize each set with a SINGLE per-set scalar mean/var over all valid elements x"""
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model)); self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        d = x.size(-1)
        if pad_mask is not None:
            v = (~pad_mask).unsqueeze(-1).to(x.dtype)
            n = v.sum(dim=(1, 2), keepdim=True).clamp(min=1) * d
            mu = (x * v).sum(dim=(1, 2), keepdim=True) / n
            var = (((x - mu) ** 2) * v).sum(dim=(1, 2), keepdim=True) / n
        else:
            mu = x.mean(dim=(1, 2), keepdim=True)
            var = x.var(dim=(1, 2), keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(var + self.eps) * self.gamma + self.beta


class MABpp(nn.Module):
    """Clean-path, pre-norm SetNorm Multihead Attention Block."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, norm_q: bool = True):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.ReLU(inplace=True),
                                nn.Linear(4 * d_model, d_model))
        self.norm_kv = SetNorm(d_model); self.norm_h = SetNorm(d_model)
        self.norm_q = SetNorm(d_model) if norm_q else None

    def forward(self, X, Y, q_mask=None, kv_mask=None):
        Xn = self.norm_q(X, q_mask) if self.norm_q is not None else X
        float_kv = kv_mask.float() * -1e4 if (kv_mask is not None and kv_mask.dtype == torch.bool) else kv_mask
        a, _ = self.attn(Xn, self.norm_kv(Y, kv_mask), Y, key_padding_mask=float_kv)
        H = X + a
        return H + self.ff(self.norm_h(H, q_mask))


class SigmoidMABpp(nn.Module):
    """MABpp with NON-COMPETITIVE SIGMOID cross-attention (Ramapuram et al. 2024, arXiv 2409.04431):"""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0,
                 norm_q: bool = True, learnable_bias: bool = False):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads; self.dh = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model); self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model); self.wo = nn.Linear(d_model, d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.ReLU(inplace=True),
                                nn.Linear(4 * d_model, d_model))
        self.norm_kv = SetNorm(d_model); self.norm_h = SetNorm(d_model)
        self.norm_q = SetNorm(d_model) if norm_q else None
        self.drop = nn.Dropout(dropout)
        self.bias = nn.Parameter(torch.zeros(1)) if learnable_bias else None

    def forward(self, X, Y, q_mask=None, kv_mask=None):
        Xn = self.norm_q(X, q_mask) if self.norm_q is not None else X
        Yn = self.norm_kv(Y, kv_mask)
        B, Lq, d = Xn.shape; Lk = Yn.size(1)
        q = self.wq(Xn).view(B, Lq, self.h, self.dh).transpose(1, 2)
        k = self.wk(Yn).view(B, Lk, self.h, self.dh).transpose(1, 2)
        v = self.wv(Y ).view(B, Lk, self.h, self.dh).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        if kv_mask is not None:
            nval = (~kv_mask).sum(1).clamp(min=1).to(scores.dtype)
            b = -torch.log(nval).view(B, 1, 1, 1)
        else:
            b = -math.log(max(Lk, 1))
        if self.bias is not None:
            b = b + self.bias
        A = torch.sigmoid(scores + b)
        if kv_mask is not None:
            A = A.masked_fill(kv_mask[:, None, None, :], 0.0)
        a = (self.drop(A) @ v).transpose(1, 2).reshape(B, Lq, d)
        a = self.wo(a)
        H = X + a
        return H + self.ff(self.norm_h(H, q_mask))


class ISABpp(nn.Module):
    """ISAB++ (SetNorm + clean-path residuals).  inc22 = nc_attn 'mab0': mab0 is the non-competitive"""
    def __init__(self, d_model: int, n_heads: int, m_inducing: int, dropout: float = 0.0):
        super().__init__()
        self.I = nn.Parameter(torch.empty(1, m_inducing, d_model)); nn.init.xavier_uniform_(self.I)
        self.mab0 = MABpp(d_model, n_heads, dropout, norm_q=False)
        self.mab1 = MABpp(d_model, n_heads, dropout, norm_q=True)

    def forward(self, X, pad_mask=None):
        I = self.I.expand(X.size(0), -1, -1)
        H = self.mab0(I, X, q_mask=None, kv_mask=pad_mask)
        return self.mab1(X, H, q_mask=pad_mask, kv_mask=None)


class MABorig(nn.Module):
    """MAB nhu Set Transformer goc (Lee et al. 2019, cong thuc 6-7):"""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, norm_q: bool = True):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.ReLU(inplace=True),
                                nn.Linear(4 * d_model, d_model))
        self.norm0 = nn.LayerNorm(d_model); self.norm1 = nn.LayerNorm(d_model)

    def forward(self, X, Y, q_mask=None, kv_mask=None):
        float_kv = kv_mask.float() * -1e4 if (kv_mask is not None and kv_mask.dtype == torch.bool) else kv_mask
        a, _ = self.attn(X, Y, Y, key_padding_mask=float_kv)
        H = self.norm0(X + a)
        return self.norm1(H + self.ff(H))


class ISABorig(nn.Module):
    """ISAB goc (Lee 2019, cong thuc 10): hai MAB hau chuan hoa, khong SetNorm, khong clean path."""
    def __init__(self, d_model: int, n_heads: int, m_inducing: int, dropout: float = 0.0):
        super().__init__()
        self.I = nn.Parameter(torch.empty(1, m_inducing, d_model)); nn.init.xavier_uniform_(self.I)
        self.mab0 = MABorig(d_model, n_heads, dropout, norm_q=False)
        self.mab1 = MABorig(d_model, n_heads, dropout, norm_q=True)

    def forward(self, X, pad_mask=None):
        I = self.I.expand(X.size(0), -1, -1)
        H = self.mab0(I, X, q_mask=None, kv_mask=pad_mask)
        return self.mab1(X, H, q_mask=pad_mask, kv_mask=None)

def sinkhorn_log(affinity: torch.Tensor, pad_mask: torch.Tensor,
                 eps: float = 0.05, n_iters: int = 5) -> torch.Tensor:
    """Log-domain Sinkhorn: doubly-normalised (approx doubly-stochastic) peak->slot assignment so a"""
    la = affinity / eps
    la = la.masked_fill(pad_mask.unsqueeze(1), -1e9)
    for _ in range(n_iters):
        la = la - torch.logsumexp(la, dim=1, keepdim=True)
        la = la.masked_fill(pad_mask.unsqueeze(1), -1e9)
        la = la - torch.logsumexp(la, dim=2, keepdim=True)
        la = la.masked_fill(pad_mask.unsqueeze(1), -1e9)
    return torch.exp(la)


class AdaptiveSlotDecoder(nn.Module):
    """Slots = panel donors (K=45).  free-slot init -> GSANet attr-guided refine -> MESH Sinkhorn-OT"""

    def __init__(self, d_model: int,
                 n_iters: int = 3, ot_eps: float = 0.05, ot_iters: int = 5,
                 gumbel_temp: float = 1.0, dropout: float = 0.1):
        super().__init__()
        self.n_iters = n_iters
        self.ot_eps = ot_eps
        self.ot_iters = ot_iters
        self.gumbel_temp = gumbel_temp
        self.scale = math.sqrt(d_model)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.gru = nn.GRUCell(d_model, d_model)
        self.slot_norm1 = nn.LayerNorm(d_model)
        self.slot_norm2 = nn.LayerNorm(d_model)
        self.slot_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

        self.gsanet_proj = nn.Linear(d_model, d_model)
        self.gsanet_gate = nn.Linear(d_model, 1)

        self.gate_head = nn.Linear(d_model, 1)
        self.cls_head  = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, H: torch.Tensor, pad_mask: torch.Tensor, init_slots: torch.Tensor,
                attr_logits: torch.Tensor | None = None) -> dict:
        B, _, d = H.shape
        K = init_slots.shape[1]

        slots = init_slots.clone()

        if attr_logits is not None:
            attr_w = torch.softmax(attr_logits, dim=-1)
            attr_w = attr_w[..., :K]
            attr_w = attr_w * (~pad_mask).float().unsqueeze(-1)
            attr_agg = attr_w.transpose(1, 2) @ H
            attr_agg = self.gsanet_proj(attr_agg)
            g = torch.sigmoid(self.gsanet_gate(attr_agg))
            slots = slots + g * attr_agg

        K_h = self.k_proj(H)
        V_h = self.v_proj(H)
        for _ in range(self.n_iters):
            Q = self.q_proj(self.slot_norm1(slots))
            affinity = (Q @ K_h.transpose(1, 2)) / self.scale
            A = torch.softmax(affinity.masked_fill(pad_mask.unsqueeze(1), -1e9), dim=1) * (~pad_mask).unsqueeze(1).to(affinity.dtype)
            A = A / A.sum(dim=2, keepdim=True).clamp(min=1e-8)
            updates = A @ V_h
            slots = self.gru(updates.reshape(B * K, d), slots.reshape(B * K, d)).reshape(B, K, d)
            slots = slots + self.slot_ffn(self.slot_norm2(slots))

        gate_logit = self.cls_head(slots).squeeze(-1)
        if False:
            u = torch.rand_like(gate_logit).clamp(1e-7, 1 - 1e-7)
            logistic = torch.log(u) - torch.log1p(-u)
            gate = torch.sigmoid((gate_logit + logistic) / self.gumbel_temp)
        else:
            gate = torch.sigmoid(gate_logit)

        cls_raw    = self.cls_head(slots).squeeze(-1)
        logits_cls = gate_logit

        return {
            "logits_cls":  logits_cls,
            "gate":        gate,
            "gate_logit":  gate_logit,
        }


class SetTransformerMixture(nn.Module):
    """`inc22_fixed_aslot` model.  Fixed architecture (no flag zoo).  Parameter names match the"""

    _AOFF = 30

    def __init__(self, n_loci: int = 24, d_locus: int = 16, d_model: int = 128, n_heads: int = 4,
                 n_isab: int = 2, m_inducing: int = 32, n_classes: int = 45, dropout: float = 0.1,
                 n_token_feats: int = 8, n_freq: int = 8, d_num_emb: int = 8, periodic_sigma: float = 0.3,
                 n_slot_iters: int = 3, ot_eps: float = 0.05, ot_iters: int = 5, gumbel_temp: float = 1.0,
                 donor_geno: torch.Tensor | None = None, donor_geno_mask: torch.Tensor | None = None,
                 owner_lut: torch.Tensor | None = None):
        super().__init__()
        assert owner_lut is not None, "inc22 (set_of_set/feas_filter) needs owner_lut"
        self.n_loci = n_loci
        self.d_model = d_model
        self.n_classes = n_classes
        self.n_token_feats = n_token_feats

        self.register_buffer("owner_lut", owner_lut.float())

        n_num = n_token_feats - 1
        self.locus_embed = nn.Embedding(n_loci + 1, d_locus, padding_idx=n_loci)
        self.register_buffer("feat_mean", torch.zeros(n_num))
        self.register_buffer("feat_std", torch.ones(n_num))
        self.num_embed = PeriodicNumEmbedding(n_num, d_num_emb, n_freq, periodic_sigma)
        proj_in = d_locus + self.num_embed.out_dim
        self.input_proj = nn.Linear(proj_in, d_model)

        self.encoder = nn.ModuleList(
            [ISABorig(d_model, n_heads, m_inducing, dropout) for _ in range(n_isab)])

        self.cls_decoder_module = AdaptiveSlotDecoder(
            d_model,
            n_iters=n_slot_iters, ot_eps=ot_eps, ot_iters=ot_iters,
            gumbel_temp=gumbel_temp, dropout=dropout,
        )
        self.free_slots = nn.Parameter(torch.randn(n_classes, d_model) * 0.02)


        self.attr_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes + 1))


    def _project_tokens(self, tokens, mask, apply_feas: bool = True):
        locus_idx = tokens[:, :, 0].long().clamp(0, self.n_loci - 1)
        continuous = tokens[:, :, 1:self.n_token_feats]
        continuous = (continuous - self.feat_mean) / self.feat_std
        locus_emb = self.locus_embed(locus_idx)
        num = self.num_embed(continuous)
        x = self.input_proj(torch.cat([locus_emb, num], dim=-1))
        x = x * mask.unsqueeze(-1)
        pad_mask = ~mask
        if apply_feas:
            bi = (tokens[..., 1] * 10).round().long() + self._AOFF
            bi = bi.clamp(0, self.owner_lut.size(1) - 1)
            feas = self.owner_lut[locus_idx, bi].sum(-1) > 0
            x = x * feas.unsqueeze(-1).to(x.dtype)
            pad_mask = pad_mask | ~feas
        return x, pad_mask

    def _encode_set(self, tokens, mask):
        """Returns (H, pad_mask).  set_of_set: split peaks into private (n_car==1) / shared"""
        x0, pad_mask = self._project_tokens(tokens, mask, apply_feas=False)
        li = tokens[..., 0].long().clamp(0, self.n_loci - 1)
        bi = (tokens[..., 1] * 10).round().long() + self._AOFF
        bi = bi.clamp(0, self.owner_lut.size(1) - 1)
        n_car = self.owner_lut[li, bi].sum(-1)
        is_valid = ~pad_mask
        is_priv = (n_car == 1) & is_valid
        is_shar = (n_car != 1) & is_valid
        priv_pm = ~is_priv
        shar_pm = ~is_shar
        H = x0
        for isab in self.encoder:
            H = isab(H, pad_mask=pad_mask)
        H = H * (~pad_mask).unsqueeze(-1).to(H.dtype)
        return H, pad_mask

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """inc22 forward = the _forward_aslot path of SetTransformerMixture."""
        H, pad_mask = self._encode_set(tokens, mask)
        B = tokens.size(0)

        init_slots = self.free_slots.unsqueeze(0).expand(B, -1, -1)

        attr_raw = self.attr_head(H)
        slot_out = self.cls_decoder_module(H, pad_mask, init_slots, attr_logits=attr_raw)

        out = {
            "logits_cls":   slot_out["logits_cls"],
            "logits_attr":  attr_raw,
        }
        out["gate"] = slot_out["gate"]
        out["gate_logit"] = slot_out["gate_logit"]
        return out
