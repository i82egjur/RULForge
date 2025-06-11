# models/similarity/utils.py
import torch
import os

def save_model(model: torch.nn.Module, path: str):
    """
    Guarda los pesos del modelo en 'path'.
    """
    # Asegúrate de que el directorio existe
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Guarda únicamente el state_dict
    torch.save(model.state_dict(), path)


def load_model(model_class, path, input_dim, hidden_dims, num_heads):
    """
    Carga pesos desde 'path' y devuelve una instancia del modelo (en modo eval).
    
    Args:
        model_class: clase del modelo, debe aceptar 'cfg' como argumento de init.
        path: ruta al fichero con los pesos (.pth, .pt, etc.).
        cfg: objeto o dict con la configuración necesaria para instanciar el modelo.
    
    Returns:
        model: instancia de model_class cargada con los pesos y en modo eval.
    """
    # Instancia el modelo
    model = model_class(input_dim, hidden_dims, num_heads)
    # Determina dispositivo disponible
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = "cpu"

    # Carga el checkpoint en el dispositivo apropiado
    state_dict = torch.load(path, map_location=device)
    # Asigna los pesos al modelo
    model.load_state_dict(state_dict)
    # Pasa el modelo al dispositivo y colócalo en modo evaluación
    model.to(device)
    model.eval()
    return model