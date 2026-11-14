import torch
from torch.utils.data import DataLoader, Dataset, random_split

def get_dataloaders(dataset: Dataset, batch_size: int = 32, seed: int = 42):
  generator = torch.Generator().manual_seed(seed)

  # Create deterministic 80/10/10 split
  train_ds, val_ds, test_ds = random_split(
      dataset, [0.8, 0.1, 0.1], generator=generator
  )

  train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
  val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
  test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

  return train_loader, val_loader, test_loader