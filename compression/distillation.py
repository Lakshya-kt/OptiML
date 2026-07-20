"""
Knowledge Distillation
----------------------
Trains a small student model to match a larger teacher's soft predictions
(temperature-scaled KL divergence) plus the normal hard-label loss.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def distill(teacher: nn.Module, student: nn.Module, train_loader, device,
            epochs: int = 5, temperature: float = 4.0, alpha: float = 0.5,
            lr: float = 1e-3) -> nn.Module:
    teacher = teacher.eval().to(device)
    student = copy.deepcopy(student).to(device)
    opt = torch.optim.Adam(student.parameters(), lr=lr)

    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            with torch.no_grad():
                teacher_logits = teacher(x)

            student_logits = student(x)

            hard_loss = F.cross_entropy(student_logits, y)
            soft_loss = F.kl_div(
                F.log_softmax(student_logits / temperature, dim=1),
                F.softmax(teacher_logits / temperature, dim=1),
                reduction="batchmean",
            ) * (temperature ** 2)

            loss = alpha * hard_loss + (1 - alpha) * soft_loss
            opt.zero_grad()
            loss.backward()
            opt.step()

    return student
