# src/layers/attention.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt
from ..bandit.solver import LinUCBSolver

class BanditAttention(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        sparsity_k=32,
        bandit_alpha=0.1,
        warmup_steps=50,
        ablation_mode="none",
        # New options
        use_amp=True,
        use_checkpoint=True,
        cpu_solver=True,
        chunk_size=256,          # CPU chunk over key dimension (T)
        warmup_limit=128         # cap warmup token-slice
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.k = sparsity_k
        self.warmup_steps = warmup_steps
        self.ablation_mode = ablation_mode
        self.step_counter = 0

        # Visualization cache
        self.last_attn_probs = None

        # Projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # Bandit brain
        gamma_val = 1.0 if ablation_mode == "no_dynamic" else 0.99
        self.solver = LinUCBSolver(dim=self.head_dim * 2, alpha=bandit_alpha, gamma=gamma_val)

        # Options
        self.use_amp = use_amp
        self.use_checkpoint = use_checkpoint
        self.cpu_solver = cpu_solver
        self.chunk_size = chunk_size
        self.warmup_limit = warmup_limit

    def _bandit_update_step(self, context, grad, attn_weights):
        if self.ablation_mode == "no_bandit":
            return
        with torch.no_grad():
            reward = attn_weights * torch.abs(grad) * 100.0
            context_flat = context.reshape(-1, context.shape[-1])
            reward_flat = reward.reshape(-1)
            self.solver.update(context_flat, reward_flat)

    def _estimate_bandit_topk_indices_streaming(self, q, k, k_val):
        """
        Compute bandit scores in CPU chunks along key dimension and return top-k indices per (B,H,T).
        Avoids building a full T x T tensor on GPU.
        """
        B, H, T, D = q.shape

        # Prepare CPU tensors
        device = q.device
        bandit_scores_cpu = torch.empty((B, H, T, T), dtype=torch.float32, device='cpu')

        # Move needed slices to CPU on the fly, process in chunks
        # q: (B,H,T,D) -> keep on device; we will move per chunk context to CPU
        with torch.no_grad():
            for start in range(0, T, self.chunk_size):
                end = min(start + self.chunk_size, T)
                k_chunk = k[..., start:end, :]                    # (B,H,chunk,D)
                # Build context for all (T x chunk) pairs: cat([q_t, k_i])
                # q_ex: (B,H,T,chunk,D), k_ex: (B,H,T,chunk,D)
                q_ex = q.unsqueeze(3).expand(B, H, T, end - start, D)
                k_ex = k_chunk.unsqueeze(2).expand(B, H, T, end - start, D)
                context = torch.cat([q_ex, k_ex], dim=-1)         # (B,H,T,chunk,2D)

                # Flatten to rows of (2D), move to CPU for solver
                ctx_flat = context.reshape(-1, 2 * D).to('cpu')
                # scores_flat = self.solver.estimate_reward(ctx_flat)  # (B*H*T*chunk,)
                # YENİ HALİ (Bunu yapıştırın):
                # Bu hesaplama sadece indeks seçimi içindir, gradyan tutmaya gerek yok.
                with torch.no_grad():
                    scores_flat = self.solver.estimate_reward(ctx_flat)
                scores_chunk = scores_flat.view(B, H, T, end - start)

                # Write back to CPU buffer
                bandit_scores_cpu[..., start:end] = scores_chunk

                # Free intermediates early
                del k_chunk, q_ex, k_ex, context, ctx_flat, scores_flat, scores_chunk

            # Now compute top-k indices over key dimension on CPU, then move indices to device
            k_val = min(k_val, T)
            # torch.topk returns both values and indices; we only need indices
            _, topk_idx_cpu = torch.topk(bandit_scores_cpu, k=k_val, dim=-1, largest=True, sorted=False)
            topk_idx = topk_idx_cpu.to(device)

            del bandit_scores_cpu, topk_idx_cpu

        return topk_idx

    def forward(self, x, mask=None):
        B, T, C = x.shape
        H, D = self.num_heads, self.head_dim

        autocast_ctx = torch.cuda.amp.autocast if (self.use_amp and x.is_cuda) else torch.cpu.amp.autocast
        # cpu autocast is a no-op, but keeps structure clean

        def core_forward(inp):
            # Projections (AMP-friendly)
            with autocast_ctx():
                q = self.q_proj(inp).view(B, T, H, D).transpose(1, 2)  # (B,H,T,D)
                k = self.k_proj(inp).view(B, T, H, D).transpose(1, 2)
                v = self.v_proj(inp).view(B, T, H, D).transpose(1, 2)

                # Warmup
                if self.training:
                    self.step_counter += 1
                is_warmup = self.step_counter < self.warmup_steps

                # Dense scaled dot-product scores (stays on device)
                attn_scores = (q @ k.transpose(-2, -1)) / (D ** 0.5)   # (B,H,T,T)

                # Bandit sparsification
                top_k_indices = None
                if not is_warmup:
                    if self.ablation_mode == "no_bandit":
                        bandit_scores = torch.randn(B, H, T, T, device=inp.device, dtype=attn_scores.dtype)
                        k_val = min(self.k, T)
                        _, top_k_indices = torch.topk(bandit_scores, k=k_val, dim=-1, largest=True, sorted=False)
                        del bandit_scores
                    else:
                        # Streamed/CPU bandit indices (no giant T×T on GPU)
                        k_val = min(self.k, T)
                        top_k_indices = self._estimate_bandit_topk_indices_streaming(q, k, k_val)

                    # Apply sparsity mask
                    sparsity_mask = torch.full_like(attn_scores, float('-inf'))
                    sparsity_mask.scatter_(-1, top_k_indices, torch.zeros_like(attn_scores))
                    attn_scores = attn_scores + sparsity_mask

                if mask is not None:
                    attn_scores = attn_scores + mask

                attn_probs = F.softmax(attn_scores, dim=-1)

                # Visualization cache only in eval
                if not self.training:
                    self.last_attn_probs = attn_probs.detach().float().cpu()

                # Hooks (warmup and sparse update)
                if self.training and self.ablation_mode != "no_bandit":
                    if not is_warmup and top_k_indices is not None:
                        saved_q, saved_k = q, k
                        saved_indices = top_k_indices
                        saved_probs = attn_probs

                        def hook_sparse(grad):
                            with torch.no_grad():
                                g_sel = torch.gather(grad, 3, saved_indices)
                                w_sel = torch.gather(saved_probs, 3, saved_indices)

                                # Reconstruct context only for selected indices
                                # q_sel: (B,H,T,k,D)
                                q_sel = saved_q.unsqueeze(3).expand(-1, -1, -1, self.k, -1)
                                # Gather k along selected indices
                                k_unsq = saved_k.unsqueeze(2).expand(-1, -1, T, -1, -1)
                                idx_exp = saved_indices.unsqueeze(-1).expand(-1, -1, -1, -1, D)
                                k_sel = torch.gather(k_unsq, 3, idx_exp)  # (B,H,T,k,D)
                                c_sel = torch.cat([q_sel, k_sel], dim=-1) # (B,H,T,k,2D)

                                # Update on CPU for safety
                                self._bandit_update_step(c_sel.to('cpu'), g_sel.to('cpu'), w_sel.to('cpu'))
                            return grad
                        # attn_probs.register_hook(hook_sparse)
                        # YENİ HALİ (Bunu yapıştırın):
                        if attn_probs.requires_grad:
                            attn_probs.register_hook(hook_sparse)
                    else:
                        # Warmup hook: single (b=0,h=0) head with capped tokens
                        saved_q, saved_k = q, k
                        saved_probs = attn_probs

                        def hook_warmup(grad):
                            with torch.no_grad():
                                b_idx, h_idx = 0, 0
                                limit = min(T, self.warmup_limit)

                                q_sub = saved_q[b_idx, h_idx, :limit]     # (limit,D)
                                k_sub = saved_k[b_idx, h_idx, :limit]     # (limit,D)
                                g_sub = grad[b_idx, h_idx, :limit, :limit]
                                w_sub = saved_probs[b_idx, h_idx, :limit, :limit]

                                q_ex = q_sub.unsqueeze(1).expand(-1, limit, -1)  # (limit,limit,D)
                                k_ex = k_sub.unsqueeze(0).expand(limit, -1, -1)  # (limit,limit,D)
                                c_sub = torch.cat([q_ex, k_ex], dim=-1)          # (limit,limit,2D)

                                self._bandit_update_step(c_sub.to('cpu'), g_sub.to('cpu'), w_sub.to('cpu'))
                            return grad
                        # ESKİ HALİ:
                        # attn_probs.register_hook(hook_warmup)

                        # YENİ HALİ (Bunu yapıştırın):
                        if attn_probs.requires_grad:
                            attn_probs.register_hook(hook_warmup)

                # Weighted sum and output
                out = attn_probs @ v                                 # (B,H,T,D)
                out = out.transpose(1, 2).contiguous().view(B, T, C) # (B,T,C)
                out = self.out_proj(out)
                return out

        # Optional gradient checkpointing around the core forward
        if self.use_checkpoint and self.training:
            # checkpoint requires inputs to have requires_grad; ensure this
            x_ckpt = x if x.requires_grad else x.requires_grad_(True)
            return ckpt(core_forward, x_ckpt)
        else:
            return core_forward(x)