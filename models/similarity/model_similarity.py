from models.similarity import model, trainer, utils
import torch
from types import SimpleNamespace

def make_hidden_dims(input_dim: int,
                     min_dim: int = 2,
                     reduction_factor: float = 2.0) -> list[int]:
    """
    Genera una lista de dimensiones:
      [input_dim/f, input_dim/f^2, ..., >= min_dim]
    """
    dims = []
    curr = input_dim
    while True:
        nxt = max(min_dim, int(curr / reduction_factor))
        if nxt >= curr or curr <= min_dim:
            break
        dims.append(nxt)
        curr = nxt
    return dims

def pick_num_heads(embed_dim: int,
                   max_heads: int = 4) -> int:
    """
    Escoge el número máximo de cabezas tal que divida embed_dim.
    """
    for h in range(max_heads, 0, -1):
        if embed_dim % h == 0:
            return h
    return 1

def train_method_similarity(train_loader, val_loader):
    x_batch, _, _ = next(iter(train_loader))
    input_dim = x_batch.size(2)
    hidden_dims = make_hidden_dims(input_dim=input_dim,
                                min_dim=2,
                                reduction_factor=2.0)
    num_heads = pick_num_heads(embed_dim=input_dim, max_heads=4)

    modelo = model.SMSAE(input_dim, hidden_dims, num_heads).to("cpu")
    optimizer = torch.optim.Adam(modelo.parameters(), lr=1e-3)

    cfg = SimpleNamespace(
            OMEGA_1=0.2,
            OMEGA_2=0.8
        )
    trainer_fun = trainer.Trainer(modelo, optimizer, cfg, "cpu")
    trainer_fun.fit(train_loader, val_loader, epochs=50)
    utils.save_model(modelo, "models_db/best_model.pth")

  
    
    return modelo
