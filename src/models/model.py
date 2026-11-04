import torch
import torch.nn as nn
import torch.nn.functional as F

class NeutrinoTransformer(nn.Module):
    def __init__(self, num_particle_features=4, num_global_features=3, num_classes=3, d_model=128, nhead=4, num_layers=3):
        super().__init__()
        self.particle_embedding = nn.Linear(num_particle_features, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            batch_first=True,
            dropout=0.1
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.global_mlp = nn.Sequential(
            nn.Linear(num_global_features, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model // 2),
            nn.ReLU()
        )

        combined_dim = d_model + (d_model // 2)

        self.regression_head = nn.Sequential(
            nn.Linear(combined_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )

        self.classification_head = nn.Sequential(
            nn.Linear(combined_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, src_particles, src_globals, src_key_padding_mask):
        x_particles = self.particle_embedding(src_particles)
        transformer_out = self.transformer_encoder(x_particles, src_key_padding_mask=src_key_padding_mask)

        mask_expanded = src_key_padding_mask.unsqueeze(-1)
        transformer_out = transformer_out.masked_fill(mask_expanded, 0.0)

        actual_lengths = (~src_key_padding_mask).sum(dim=1, keepdim=True).clamp(min=1)
        pooled_particles = transformer_out.sum(dim=1) / actual_lengths

        processed_globals = self.global_mlp(src_globals)
        fused_features = torch.cat([pooled_particles, processed_globals], dim=-1)

        raw_p4 = self.regression_head(fused_features)
        pred_enu = raw_p4[:, 0].unsqueeze(dim=-1)
        pred_dir = F.normalize(raw_p4[:, 1:], p=2, dim=-1)
        pred_p4 = torch.cat([pred_enu, pred_dir], dim=-1)

        pred_flavor = self.classification_head(fused_features)
        return pred_p4, pred_flavor
