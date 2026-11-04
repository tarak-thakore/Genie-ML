import os
import sys
import yaml
import math
import torch
import polars as pl
from torch.utils.data import DataLoader, random_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

from src.data.dataset import NeutrinoDataSet
from src.models.model import NeutrinoTransformer
from src.training.engine import train_loop, validate_loop

def main():
    config_path = os.path.join(os.path.dirname(__file__), '../config/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    csvfile = os.path.join(config['Data_DIR'], config['CSVFILE'])
    branches_to_read = (config['branches_scalar_selected'] + 
                        config['branches_vector_selected'] + 
                        config['branches_target_selected'] + 
                        config['branches_scalar_filter'])
    
    print(f"Reading dataframe from: {csvfile}")
    try:
        df_raw = pl.read_csv(csvfile).select(branches_to_read)
    except FileNotFoundError:
        print(f"Dataset not found at {csvfile}. Running with mock evaluation setup or skipping execution.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = NeutrinoDataSet(df_raw, config, device=device, hoard_on_gpu=True)

    total_size = len(dataset)
    train_size = math.ceil(0.70 * total_size)
    val_size = math.ceil(0.20 * total_size)
    holdout_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, _ = random_split(dataset, [train_size, val_size, holdout_size])

    train_dataloader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)

    model = NeutrinoTransformer(
        num_particle_features=4,
        num_global_features=len(config['branches_scalar_selected']),
        d_model=128,
        num_classes=3,
        num_layers=5
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'])
    criterion_reg = torch.nn.MSELoss()
    criterion_class = torch.nn.CrossEntropyLoss()

    print("Starting Modular Training Loop...")
    for epoch in range(config['epochs']):
        train_loss, train_reg, train_class = train_loop(
            train_dataloader, model, optimizer, criterion_reg, criterion_class, device,
            config['branches_vector_selected'], config['branches_scalar_selected'], config['branches_target_selected']
        )
        val_loss, val_reg, val_class = validate_loop(
            val_dataloader, model, criterion_reg, criterion_class, device,
            config['branches_vector_selected'], config['branches_scalar_selected'], config['branches_target_selected']
        )
        print(f"Epoch {epoch+1:02d}: Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f}")

if __name__ == "__main__":
    main()
