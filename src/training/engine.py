import torch

def train_loop(dataloader, model, optimizer, criterion_reg, criterion_class, device, branches_vector_selected, branches_scalar_selected, branches_scalar_target):
    model.train()
    total_loss_reg, total_loss_class, total_loss = 0, 0, 0

    for batch in dataloader:
        particles = torch.stack([batch[col].to(device, non_blocking=True) for col in branches_vector_selected], dim=-1)
        scalars = torch.stack([batch[col].to(device, non_blocking=True) for col in branches_scalar_selected], dim=-1)
        padding_mask = batch["attention_mask"].to(device, non_blocking=True)

        y_reg = torch.stack([batch[col].to(device, non_blocking=True) for col in branches_scalar_target[:4]], dim=-1)
        y_class = batch["nuPDG_truth"].long().to(device, non_blocking=True)

        optimizer.zero_grad()
        pred_p4, pred_flavor = model(particles, scalars, padding_mask)

        loss_reg = criterion_reg(pred_p4, y_reg)
        loss_class = criterion_class(pred_flavor, y_class)
        combined_loss = 1.0 * loss_reg + 1.0 * loss_class

        combined_loss.backward()
        optimizer.step()

        total_loss_reg += loss_reg.item()
        total_loss_class += loss_class.item()
        total_loss += combined_loss.item()

    return total_loss / len(dataloader), total_loss_reg / len(dataloader), total_loss_class / len(dataloader)

def validate_loop(dataloader, model, criterion_reg, criterion_class, device, branches_vector_selected, branches_scalar_selected, branches_scalar_target):
    model.eval()
    total_loss_reg, total_loss_class, total_loss = 0, 0, 0

    with torch.no_grad():
        for batch in dataloader:
            particles = torch.stack([batch[col].to(device) for col in branches_vector_selected], dim=-1)
            scalars = torch.stack([batch[col].to(device) for col in branches_scalar_selected], dim=-1)
            padding_mask = batch["attention_mask"].to(device)

            y_reg = torch.stack([batch[col].to(device) for col in branches_scalar_target[:4]], dim=-1)
            y_class = batch["nuPDG_truth"].long().to(device)

            pred_p4, pred_flavor = model(particles, scalars, padding_mask)

            loss_reg = criterion_reg(pred_p4, y_reg)
            loss_class = criterion_class(pred_flavor, y_class)
            combined_loss = 1.0 * loss_reg + 1.0 * loss_class

            total_loss_reg += loss_reg.item()
            total_loss_class += loss_class.item()
            total_loss += combined_loss.item()

    return total_loss / len(dataloader), total_loss_reg / len(dataloader), total_loss_class / len(dataloader)
