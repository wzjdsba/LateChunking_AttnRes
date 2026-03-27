import torch
import torch.nn as nn
import torch.nn.functional as F


class ChunkAttnResFusion(nn.Module):
    """
    Ours V2: 动态因果块自注意力融合网络 (Dynamic Causal Chunk Self-Attention)
    利用标准的 Q, K, V 投影，让当前 Chunk 动态地去匹配历史 Chunk 的语义！
    """
    def __init__(self, hidden_size=512):
        super().__init__()
        # 引入真正的注意力投影矩阵 (降维以减少参数量并防过拟合)
        self.W_q = nn.Linear(hidden_size, hidden_size // 2)
        self.W_k = nn.Linear(hidden_size, hidden_size // 2)
        self.W_v = nn.Linear(hidden_size, hidden_size)
        
        self.norm = nn.LayerNorm(hidden_size)
        self.gate = nn.Parameter(torch.zeros(1))
        
    def forward(self, chunk_embeddings):
        B, N, D = chunk_embeddings.shape
        fused_embeddings = torch.zeros_like(chunk_embeddings)
        
        normed_embs = self.norm(chunk_embeddings)
        
        # 动态计算每个块的 Q, K, V
        Q = self.W_q(normed_embs) # [B, N, D/2]
        K = self.W_k(normed_embs) # [B, N, D/2]
        V = self.W_v(normed_embs) # [B, N, D]
        
        scale = (D // 2) ** 0.5
        
        for n in range(N):
            current_chunk = chunk_embeddings[:, n, :] 
            if n == 0:
                fused_embeddings[:, n, :] = current_chunk
                continue
                
            # 当前块作为 Query: [B, 1, D/2]
            q_n = Q[:, n, :].unsqueeze(1)
            # 历史块作为 Key 和 Value: [B, n, D/2], [B, n, D]
            k_hist = K[:, :n, :]
            v_hist = V[:, :n, :]
            
            # 动态计算注意力得分 [B, 1, n]
            scores = torch.bmm(q_n, k_hist.transpose(1, 2)) / scale
            attn_weights = F.softmax(scores, dim=-1) 
            
            # 提取历史精华 [B, D]
            history_context = torch.bmm(attn_weights, v_hist).squeeze(1)
            
            # 门控残差融合
            fused_embeddings[:, n, :] = current_chunk + self.gate * history_context
            
        return fused_embeddings


class MeanHistoryFusion(nn.Module):
    """Baseline 2: 历史无脑求平均 (消融实验用，证明必须加 Attention)"""

    def __init__(self):
        super().__init__()

    def forward(self, chunk_embeddings):
        B, N, D = chunk_embeddings.shape
        fused_embeddings = torch.zeros_like(chunk_embeddings)
        for n in range(N):
            current_chunk = chunk_embeddings[:, n, :]
            if n == 0:
                fused_embeddings[:, n, :] = current_chunk
                continue
            # 暴力把前面的历史全部求平均加进来
            history_context = chunk_embeddings[:, :n, :].mean(dim=1)
            fused_embeddings[:, n, :] = current_chunk + history_context
        return fused_embeddings