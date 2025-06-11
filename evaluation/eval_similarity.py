from models.similarity.utils import load_model
import torch 
import numpy as np
from models.similarity.model import SMSAE
from models.similarity import model_similarity

def predict_health_indicator(model, loader, device):
    model.eval()
    H_pred = []
    with torch.no_grad():
        for x_batch, _, mask in loader:
            x_batch = x_batch.to(device)
            mask    = mask.to(device)
            # forward en la parte encoder → obtenemos l_pred
            _, l_pred = model(x_batch, mask=mask)
            # l_pred: [B, T, 1] → pásalo a numpy y quita la última dim
            H_pred.extend(l_pred.cpu().squeeze(-1).numpy())
    return H_pred



def eval_method_similarity(test_loader, H_train_pred):
    x_batch, _, _ = next(iter(test_loader))
    input_dim = x_batch.size(2)
    hidden_dims = model_similarity.make_hidden_dims(input_dim=input_dim,
                                min_dim=2,
                                reduction_factor=2.0)
    num_heads = model_similarity.pick_num_heads(embed_dim=input_dim, max_heads=4)

    model = load_model(model_class=SMSAE, 
                       path="models_db/best_model.pth", 
                       input_dim=input_dim, hidden_dims=hidden_dims, num_heads=num_heads)
    


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H_test_pred = predict_health_indicator(model, test_loader, device)
    H_library = H_train_pred  
    T_list     = [h.shape[0] for h in H_library]
    
    ruls = predict_rul(H_test_pred, H_library, T_list, delta_T=1,
                lam=0.003, gamma=0.9, top_k=5)
    print(ruls)
    return ruls



def predict_rul(H_test, H_library, T_library, delta_T=1,
                lam=0.003, gamma=0.9, top_k=5):
    """
    H_test: lista de arrays [T_t]
    H_library: lista de arrays [T_j]
    T_library: lista de int (longitudes T_j)
    delta_T: unidad de paso (normalmente 1 ciclo)
    lam: parámetro λ de la similitud
    gamma: umbral relativo para k mejores
    top_k: número máximo de series a considerar
    """
    rul_preds = []

    for Ht in H_test:
        print(Ht)
        quit()
        Tt = Ht.shape[0]
        sims = []
        RULs = []
        for Hj, Tj in zip(H_library, T_library):
            # busca el mejor τ (desplazamiento)
            # limitamos τ para que Tt+τ ≤ Tj
            max_tau = Tj - Tt
            # vectorizamos intento de τ=0..max_tau
            # D(τ) = min_ψ Σ (Ht[i]+ψ - Hj[i+τ])²
            # la ψ óptima es mean(Hj[τ:τ+Tt] - Ht)
            Dij = []
            for tau in range(max_tau + 1):
                seg = Hj[tau:tau+Tt]
                psi = (seg - Ht).mean()
                Dij.append(np.mean((Ht + psi - seg)**2))
            Dij = np.array(Dij)
            tau_star = Dij.argmin()
            D_min = Dij[tau_star]
            # similitud
            sim = np.exp(-D_min / lam)
            sims.append(sim)
            # RUL local
            RULs.append((Tj - Tt - tau_star) * delta_T)

        sims = np.array(sims)
        # seleccionar los que cumplan sim ≥ γ·max(sim)
        thresh = gamma * sims.max()
        idx = np.where(sims >= thresh)[0]
        # si hay más de top_k, quedarnos solo con las top_k
        if idx.size > top_k:
            idx = sims[idx].argsort()[::-1][:top_k]
        # ponderar
        num = (sims[idx] * np.array(RULs)[idx]).sum()
        den = sims[idx].sum()
        rul_preds.append(num / den if den>0 else np.mean(RULs))

    return rul_preds



def extract_hi_training(modelo, train_loader):
    device = "cpu"
    modelo.eval()
    H_library = []
    with torch.no_grad():
        for x_batch, _, mask in train_loader:
            x_batch = x_batch.to(device)
            mask = mask.to(device)
            # Forward pass to get latent HI
            _, l_pred = modelo(x_batch, mask=mask)
            # Convert to numpy and store
            batch_H = l_pred.cpu().squeeze(-1).numpy()
            for seq in batch_H:
                # Truncate to actual length via mask
                seq_len = mask[0].sum().item()
                H_library.append(seq[:seq_len])
    return H_library