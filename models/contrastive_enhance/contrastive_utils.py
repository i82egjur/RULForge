import torch.nn.functional as F
import torch 
def compute_contrastive_loss(output_a, output_b, delta_t):
    return F.mse_loss(output_a-output_b, delta_t)

def compute_anchor_loss(pred, target):
    return F.mse_loss(pred, target)

def ewc_penalty(model, fisher_matrix, optimal_params):
    penalty = 0.0
    for name, param in model.named_parameters():
        # fisher_matrix[name] y optimal_params[name] tienen la misma forma que param
        diff_sq = (param - optimal_params[name]) ** 2
        term = torch.sum(fisher_matrix[name] * diff_sq)
        penalty += term
    return penalty