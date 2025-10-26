import torch
import torch.nn.functional as F

def compute_class_acc(model, loader, class_idx):
    corrects = 0
    totals = 0
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        for (batchX, batchY) in loader:
            batchX, batchY = batchX.to(device), batchY.to(device)

            outputs = model(batchX)

            correct = calc_correct_count(outputs, batchY, class_idx)

            corrects += correct
            totals += batchY.shape[0]

    return corrects / totals

def calc_correct_count(outputs, labels, class_idx):
    logits = outputs.logits if hasattr(outputs, "logits") else outputs

    predicted_binary_labels = (logits.argmax(dim=1) == class_idx)
    binary_labels = (labels == class_idx)

    correct = (predicted_binary_labels == binary_labels).sum()

    return correct

def utility_loss(outputs, labels, class_idx):
    logits = outputs.logits if hasattr(outputs, "logits") else outputs
    pos_logit = logits[:, class_idx]
    target = (labels == class_idx).float()
    return F.binary_cross_entropy_with_logits(pos_logit, target)

def sparsity_loss(weights: torch.Tensor):
    if weights.dtype == torch.bool:
        return weights.float().mean()

    return torch.mean(torch.abs(weights))
