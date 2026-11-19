import os
import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset
from typing import List

class NeutrinoDataSet(Dataset):
    def __init__(self, config: dict, device: str = "cpu", hoard_on_gpu: bool = False) -> None:
        super().__init__()

        csvfile = os.path.join(config['data_dir'], config['csvfile'])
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


        self.df_neutrino = df_raw
        self.max_particles = config['max_particles']
        self.device = device
        self.hoard_on_gpu = hoard_on_gpu

        branches_vector_selected = config['branches_vector_selected']
        branches_scalar_selected = config['branches_scalar_selected']
        branches_scalar_target = config['branches_target_selected']

        for col_name in branches_vector_selected:
            self.df_neutrino = self.df_neutrino.with_columns(
                pl.col(col_name).str.split(',').list.eval(pl.element().str.strip_chars().cast(pl.Float32)).alias(col_name)
            )

        for col_name in branches_scalar_selected:
            min_val = self.df_neutrino.select(pl.col(col_name).min()).item()
            max_val = self.df_neutrino.select(pl.col(col_name).max()).item()
            if max_val == min_val:
                self.df_neutrino = self.df_neutrino.with_columns(pl.col(col_name) * 0.0)
            else:
                self.df_neutrino = self.df_neutrino.with_columns((pl.col(col_name) - min_val) / (max_val - min_val))

        for col_name in branches_vector_selected:
            mean_val = self.df_neutrino.select(pl.col(col_name).explode().mean()).item()
            std_val = self.df_neutrino.select(pl.col(col_name).explode().std()).item()
            if std_val == 0:
                self.df_neutrino = self.df_neutrino.with_columns(pl.col(col_name) * 0.0)
            else:
                self.df_neutrino = self.df_neutrino.with_columns((pl.col(col_name) - mean_val) / std_val)

        target_length = self.max_particles
        indices = list(range(target_length))
        reference_col = branches_vector_selected[0]

        self.df_neutrino = self.df_neutrino.with_columns([
            pl.col(branches_vector_selected).list.gather(indices, null_on_oob=True).list.eval(pl.element().fill_null(0.0)),
            pl.col(reference_col).list.gather(indices, null_on_oob=True).list.eval(pl.element().is_null()).alias("attention_mask")
        ])

        # Select only CC nu_mu
        if config['cc_nu_mu_only']:
          self.df_neutrino = self.df_neutrino.filter((pl.col('ccnc_truth') == 0) & (pl.col('nuPDG_truth').abs() == 14))
          print('CC nu_mu only sample')
        else:
          print('CC, NC, all flavours included in the sample')

        self.df_neutrino = self.df_neutrino.with_columns(
            pl.when(pl.col("nuPDG_truth").abs() == 12).then(pl.lit(0))
            .when(pl.col("nuPDG_truth").abs() == 14).then(pl.lit(1))
            .when(pl.col("nuPDG_truth").abs() == 16).then(pl.lit(2))
            .otherwise(pl.lit(-1))
            .cast(pl.Int64)
            .alias("nuPDG_truth")
        )

        self.data_tensors = {}

        for col_name in branches_scalar_selected:
            self.data_tensors[col_name] = torch.tensor(self.df_neutrino[col_name].to_numpy(), dtype=torch.float32)

        for col_name in branches_vector_selected:
            self.data_tensors[col_name] = torch.tensor(np.stack(self.df_neutrino[col_name].to_list()), dtype=torch.float32)

        for col_name in branches_scalar_target[:4]:
            self.data_tensors[col_name] = torch.tensor(self.df_neutrino[col_name].to_numpy(), dtype=torch.float32)

        self.data_tensors['nuPDG_truth'] = torch.tensor(self.df_neutrino['nuPDG_truth'].to_numpy(), dtype=torch.long)
        self.data_tensors['attention_mask'] = torch.tensor(np.stack(self.df_neutrino['attention_mask'].to_list()), dtype=torch.bool)

        if self.hoard_on_gpu and torch.cuda.is_available():
            for key, tensor in self.data_tensors.items():
                self.data_tensors[key] = tensor.to(self.device)

    def __len__(self) -> int:
        return len(self.df_neutrino)

    def __getitem__(self, idx: int) -> dict:
        retval = {}
        for key in self.data_tensors.keys():
            retval[key] = self.data_tensors[key][idx]
        return retval
