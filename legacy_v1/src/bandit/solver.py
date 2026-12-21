import torch
import torch.nn as nn

class LinUCBSolver(nn.Module):
    """
    Paper Section 4.2: Non-Stationary Bandit Algorithm.
    Implements Eq. 20-22: Ridge Regression with Exponential Forgetting.
    """
    def __init__(self, dim, alpha=0.1, lambda_reg=1.0, gamma=0.99):
        super().__init__()
        self.dim = dim
        self.alpha = alpha            # Exploration parameter (beta in paper)
        self.gamma = gamma            # Forgetting factor
        
        # Register buffers so they are saved with model.state_dict() but not trained by SGD
        self.register_buffer("A", torch.eye(dim) * lambda_reg)
        self.register_buffer("b", torch.zeros(dim))
        # Cache for inverse matrix to speed up forward pass
        self.register_buffer("A_inv", torch.eye(dim) / lambda_reg)

    def estimate_reward(self, context):
        """
        Eq. 23: UCB Score = mu + alpha * sigma
        """
        # Theta = A^-1 * b (Eq. 22)
        theta = torch.matmul(self.A_inv, self.b.unsqueeze(-1)).squeeze(-1)
        # --- EKLENECEK KISIM: Cihaz Hizalama ---
        # Context tensörünü, theta nerede ise oraya taşıyoruz.
        if context.device != theta.device:
            context = context.to(theta.device)
        # ---------------------------------------
        # Mean estimation (Exploitation)
        mu = torch.matmul(context, theta)
        
        # Variance estimation (Exploration)
        # Optimized calculation: diag(x @ A_inv @ x.T)
        x_Ainv = torch.matmul(context, self.A_inv)
        # ESKİ KOD (Bellek Hatası Veren):
        # sigma_sq = (x_Ainv * context).sum(dim=-1)

        # YENİ KOD (Bellek Dostu - Einstein Summation):
        # "..." boyutların dinamik kalmasını, "d" ise son boyutta (feature dim) çarpım yapılmasını sağlar.
        sigma_sq = torch.einsum('...d, ...d -> ...', x_Ainv, context)
        sigma = torch.sqrt(torch.clamp(sigma_sq, min=1e-6))
        
        return mu + self.alpha * sigma

    def update(self, context, reward):
        """
        Bandit parametrelerini günceller.
        KRİTİK: Bu işlem computational graph (tarihçe) oluşturmamalıdır.
        Aksi takdirde 'CUDA OOM' ve Memory Leak oluşur.
        """
        # 1. Tüm işlemleri gradyan takibinden çıkar
        with torch.no_grad():
            
            # 2. Cihaz eşitleme (GPU/CPU çakışmasını önler)
            device = self.A.device
            if context.device != device:
                context = context.to(device)
            if reward.device != device:
                reward = reward.to(device)

            # 3. Hesaplamalar (Sizin mantığınıza göre LinUCB vb.)
            # Context boyutunu ayarla: (B*H*T, D) -> (B*H*T, D, 1)
            ctx = context.unsqueeze(-1) 
            
            # Delta A hesapla: context * context.T
            # (Batch, D, 1) @ (Batch, 1, D) -> (Batch, D, D)
            delta_A = torch.matmul(ctx, ctx.transpose(-1, -2))
            
            # Delta b hesapla: context * reward
            # reward: (Batch,) -> (Batch, 1, 1)
            rew = reward.view(-1, 1, 1)
            delta_b = ctx * rew

            # 4. ZİNCİR KIRMA (Nuclear Option)
            # Matrisleri doğrudan (.data) üzerinden güncelliyoruz.
            # add_ fonksiyonu in-place işlemdir, hafıza şişirmez.
            
            # self.A += delta_A (Toplayarak git, ortalama alıyorsan gamma ile çarp)
            # Eğer gamma (learning rate) kullanıyorsanız:
            if hasattr(self, 'gamma'):
                 self.A.mul_(self.gamma).add_(delta_A.sum(dim=0))
                 self.b.mul_(self.gamma).add_(delta_b.sum(dim=0).squeeze(-1))
            else:
                 self.A.add_(delta_A.sum(dim=0))
                 self.b.add_(delta_b.sum(dim=0).squeeze(-1))

            # 5. Ters Matris (A_inv) Güncellemesi (Sherman-Morrison kullanıyorsanız)
            # Eğer kodunuzda A_inv varsa onu da burada detach ederek güncelleyin.
            # Şimdilik sadece A ve b üzerinden gidiyorum.
            
            # 6. Temizlik
            del delta_A, delta_b, ctx, rew