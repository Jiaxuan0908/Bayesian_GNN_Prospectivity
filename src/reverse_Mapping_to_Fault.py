import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import os

def standardize_features(x):
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True)
    return (x - mean) / (std + 1e-6)


class BayesianPhysicsConv(nn.Module):
    def __init__(self, in_channels, out_channels, is_chem=False, chunk_size=2000000):
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels)
        self.omega_raw = nn.Parameter(torch.eye(3) * 0.1)
        self.is_chem = is_chem
        self.chunk_size = chunk_size
        self.tau = nn.Parameter(torch.tensor(1.0))
        if self.is_chem:
            self.delta = nn.Parameter(torch.zeros(3))

    def forward(self, x_src, edge_index, h_ij, num_dst_nodes, return_edge_weights=False):
        device = x_src.device
        E = edge_index.shape[1]
        if E == 0:
            if return_edge_weights:
                return torch.zeros((num_dst_nodes, self.lin.out_features), device=device), None
            return torch.zeros((num_dst_nodes, self.lin.out_features), device=device)

        Omega = torch.mm(self.omega_raw.t(), self.omega_raw)
        x_src_transformed = self.lin(x_src)
        out = torch.zeros(num_dst_nodes, self.lin.out_features, device=device)
        weight_sum = torch.zeros(num_dst_nodes, 1, device=device)
        all_w_ij = [] if return_edge_weights else None

        for i in range(0, E, self.chunk_size):
            end = min(i + self.chunk_size, E)
            edge_chunk = edge_index[:, i:end]
            h_ij_chunk = h_ij[i:end]

            if self.is_chem:
                h_shifted = (h_ij_chunk / 1000.0) - self.delta
            else:
                h_shifted = h_ij_chunk / 1000.0

            temp = torch.matmul(h_shifted, Omega)
            dist_sq = torch.sum(temp * h_shifted, dim=1)
            w_ij_chunk = torch.exp(-dist_sq * F.softplus(self.tau) + 1e-8)

            if return_edge_weights:
                all_w_ij.append(w_ij_chunk.detach().cpu())

            src_idx = edge_chunk[0]
            dst_idx = edge_chunk[1]
            msg = x_src_transformed[src_idx] * w_ij_chunk.unsqueeze(1)
            out.scatter_add_(0, dst_idx.unsqueeze(1).expand(-1, msg.size(1)), msg)
            weight_sum.scatter_add_(0, dst_idx.unsqueeze(1), w_ij_chunk.unsqueeze(1))

        out = out / (weight_sum + 1e-8)
        if return_edge_weights:
            return out, torch.cat(all_w_ij, dim=0)
        return out


class CrossModalMoE(nn.Module):
    def __init__(self, hidden_dim, num_experts=4):
        super().__init__()
        self.num_experts = num_experts
        self.struct_experts = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_experts)])
        self.chem_experts = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_experts)])
        self.gate_struct = nn.Linear(hidden_dim, num_experts)
        self.gate_chem = nn.Linear(hidden_dim, num_experts)
        self.gate_scale = nn.Linear(hidden_dim * 2, 1)

        self.struct_to_chem_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, h_struct, h_chem):
        tau_moe = 3.0
        g_struct = F.softmax(self.gate_struct(h_struct) / tau_moe, dim=-1)
        g_chem = F.softmax(self.gate_chem(h_chem) / tau_moe, dim=-1)

        out_struct = torch.zeros_like(h_struct)
        out_chem = torch.zeros_like(h_chem)
        for i in range(self.num_experts):
            out_struct += g_struct[:, i].unsqueeze(1) * F.relu(self.struct_experts[i](h_struct))
            out_chem += g_chem[:, i].unsqueeze(1) * F.relu(self.chem_experts[i](h_chem))

        struct_mask = self.struct_to_chem_gate(out_struct)
        gated_chem = out_chem * struct_mask

        alpha = torch.sigmoid(self.gate_scale(torch.cat([out_struct, gated_chem], dim=1)))
        h_fused = alpha * out_struct + (1 - alpha) * gated_chem

        return h_fused, g_struct, g_chem, alpha, struct_mask


class BayesianPhysicsGNN(nn.Module):
    def __init__(self, chem_in=12, struct_in=5, hidden_dim=256, num_experts=4):
        super().__init__()
        self.conv_chem = BayesianPhysicsConv(chem_in, hidden_dim, is_chem=True)
        self.conv_struct = BayesianPhysicsConv(struct_in, hidden_dim, is_chem=False)
        self.moe_fusion = CrossModalMoE(hidden_dim, num_experts)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(32, 1)
        )

    def forward(self, data, export_mode=False):
        num_voxels = data['pos_voxel'].size(0)

        if export_mode:
            h_chem, w_ij_chem = self.conv_chem(data['x_chem'], data['edge_index_chem'], data['h_ij_chem'], num_voxels,
                                               return_edge_weights=True)
            h_struct, w_ij_struct = self.conv_struct(data['x_struct'], data['edge_index_struct'], data['h_ij_struct'],
                                                     num_voxels, return_edge_weights=True)
        else:
            h_chem = self.conv_chem(data['x_chem'], data['edge_index_chem'], data['h_ij_chem'], num_voxels)
            h_struct = self.conv_struct(data['x_struct'], data['edge_index_struct'], data['h_ij_struct'], num_voxels)
            w_ij_chem, w_ij_struct = None, None

        h_fused, g_struct, g_chem, alpha, struct_mask = self.moe_fusion(h_struct, h_chem)
        logits = self.classifier(h_fused).squeeze()

        if export_mode:
            return {
                'logits': logits, 'h_fused': h_fused, 'alpha': alpha,
                'g_struct': g_struct, 'g_chem': g_chem,
                'struct_mask': struct_mask,
                'w_ij_chem': w_ij_chem, 'w_ij_struct': w_ij_struct
            }
        return logits


def execute_reverse_mapping(model_path, graph_data_path, struct_csv_path, output_dir):

    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    data = torch.load(graph_data_path, map_location=device)
    data['x_chem'] = standardize_features(data['x_chem'])
    data['x_struct'] = standardize_features(data['x_struct'])

    model = BayesianPhysicsGNN(chem_in=12, struct_in=5, hidden_dim=256, num_experts=4).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()


    with torch.no_grad():
        output = model(data, export_mode=True)

    probs = torch.sigmoid(output['logits']).cpu().numpy()
    w_ij_struct = output['w_ij_struct'].numpy()
    edge_index_struct = data['edge_index_struct'].cpu().numpy()


    df_edges = pd.DataFrame({
        'Struct_Node_ID': edge_index_struct[0],
        'Voxel_Node_ID': edge_index_struct[1],
        'Bayesian_Weight': w_ij_struct
    })

    df_edges['Voxel_Prob'] = probs[df_edges['Voxel_Node_ID']]
    df_edges['Weighted_Prob'] = df_edges['Bayesian_Weight'] * df_edges['Voxel_Prob']

    grouped = df_edges.groupby('Struct_Node_ID').agg(
        Total_Fluid_Flux=('Bayesian_Weight', 'sum'),
        Sum_Weighted_Prob=('Weighted_Prob', 'sum')
    ).reset_index()

    grouped['Mapped_Anomaly_Prob'] = grouped['Sum_Weighted_Prob'] / (grouped['Total_Fluid_Flux'] + 1e-8)

    df_struct = pd.read_csv(struct_csv_path)
    df_struct['Struct_Node_ID'] = df_struct.index

    df_mapped = pd.merge(df_struct, grouped, on='Struct_Node_ID', how='left')

    df_mapped = df_mapped.fillna(0)

    out_file = os.path.join(output_dir, 'GOCAD_Mapped_Fault_Plane.csv')

    export_cols = [col for col in df_mapped.columns if col not in ['Struct_Node_ID', 'Sum_Weighted_Prob']]
    df_final = df_mapped[export_cols]

    df_final.to_csv(out_file, index=False)


if __name__ == '__main__':

    MODEL_PATH = './checkpoints/model_epoch.pth'

    DATA_PATH = './predict_graph_full.pt'

    STRUCT_CSV_PATH = './structure.csv'

    OUTPUT_DIR = './export_for_plotting'

    execute_reverse_mapping(MODEL_PATH, DATA_PATH, STRUCT_CSV_PATH, OUTPUT_DIR)