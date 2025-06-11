import torch
import torch.nn.functional as F

def supcr_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.1
) -> torch.Tensor:
    """
    Supervised Contrastive Regression Loss (NT-Xent sobre parejas v1/v2).
    
    - z1, z2: tensores de embeddings (B, D)
    - labels: tensor de RUL escalado (B,)
    - temperature: factor de temperatura τ
    
    Implementación simplificada que solo considera como positivo
    el par (z1[i], z2[i]) para cada índice i.
    """
    B, D = z1.shape
    # 1) Build 2B embeddings and normalize
    z = torch.cat([z1, z2], dim=0)        # (2B, D)
    z = F.normalize(z, dim=1)             # normalizar en la dimensión de características

    # 2) Similarity matrix
    sim = torch.matmul(z, z.T)            # (2B, 2B) coseno*||z||^2 but z normalized => cos sim
    sim = sim / temperature

    # 3) Mask out self-similarities
    mask = ~torch.eye(2*B, device=z.device, dtype=torch.bool)
    exp_sim = torch.exp(sim) * mask       # exp(sim_ij) si i≠j, 0 en diagonal

    # 4) Numeradores: las parejas positivas (i ↔ i+B)
    pos_mask = torch.zeros_like(sim)
    for i in range(B):
        pos_mask[i,   i + B] = 1
        pos_mask[i+B, i    ] = 1
    pos_exp = (torch.exp(sim) * pos_mask).sum(dim=1)  # suma de exp(sim) solo en la posición positiva

    # 5) Denominadores: suma de exp(sim) sobre todas las otras muestras
    denom = exp_sim.sum(dim=1)

    # 6) Loss
    loss = -torch.log(pos_exp / denom)
    return loss.mean()


def anchor_loss(
    emb: torch.Tensor,
    labels: torch.Tensor
) -> torch.Tensor:
    """
    Anchor MSE Loss: fuerza una correlación lineal simple entre
    el embedding y el RUL escalado para evitar deriva excesiva.
    
    Aquí definimos predicción = media(embedding_i) y calculamos MSE.
    
    - emb:    tensor (B, D) -- embeddings sin proyectar
    - labels: tensor (B,)   -- RUL escalado [0,1]
    """
    # Simple regressor implícito: pred = mean de cada embedding
    pred = emb.mean(dim=1)      # (B,)
    return F.mse_loss(pred, labels)