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
        ei_chem, h_chem_vec = data['edge_index_chem'], data['h_ij_chem']
        ei_struct, h_struct_vec = data['edge_index_struct'], data['h_ij_struct']

        if export_mode:
            h_chem, w_ij_chem = self.conv_chem(data['x_chem'], ei_chem, h_chem_vec, num_voxels,
                                               return_edge_weights=True)
            h_struct, w_ij_struct = self.conv_struct(data['x_struct'], ei_struct, h_struct_vec, num_voxels,
                                                     return_edge_weights=True)
        else:
            h_chem = self.conv_chem(data['x_chem'], ei_chem, h_chem_vec, num_voxels)
            h_struct = self.conv_struct(data['x_struct'], ei_struct, h_struct_vec, num_voxels)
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


def export_results_and_weights(model_path, data_path, output_dir):

    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    data = torch.load(data_path, map_location=device)
    data['x_chem'] = standardize_features(data['x_chem'])
    data['x_struct'] = standardize_features(data['x_struct'])

    model = BayesianPhysicsGNN(chem_in=12, struct_in=5, hidden_dim=256, num_experts=4).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    with torch.no_grad():
        delta_meters = (model.conv_chem.delta.detach().cpu().numpy() * 1000).round(2)
        omega_chem = torch.mm(model.conv_chem.omega_raw.t(), model.conv_chem.omega_raw).detach().cpu().numpy()


        np.save(os.path.join(output_dir, 'delta_vector.npy'), delta_meters)
        np.save(os.path.join(output_dir, 'omega_chem.npy'), omega_chem)

    with torch.no_grad():
        output = model(data, export_mode=True)

    probs = torch.sigmoid(output['logits']).cpu().numpy()
    pos_voxel = data['pos_voxel'].cpu().numpy()
    true_labels = data['y'].cpu().numpy()

    df_voxels = pd.DataFrame({
        'X': pos_voxel[:, 0],
        'Y': pos_voxel[:, 1],
        'Z': pos_voxel[:, 2],
        'True_Label': true_labels,
        'Pred_Prob': probs,
        'MoE_Alpha_Scale': output['alpha'].cpu().numpy().flatten()
    })

    g_struct_np = output['g_struct'].cpu().numpy()
    g_chem_np = output['g_chem'].cpu().numpy()
    for i in range(g_struct_np.shape[1]):
        df_voxels[f'Struct_Expert_{i}_Weight'] = g_struct_np[:, i]
        df_voxels[f'Chem_Expert_{i}_Weight'] = g_chem_np[:, i]

    voxel_csv_path = os.path.join(output_dir, 'voxel_predictions_and_MoE.csv')
    df_voxels.to_csv(voxel_csv_path, index=False)


    struct_mask_np = output['struct_mask'].cpu().numpy()
    mask_path = os.path.join(output_dir, 'structural_constraint_mask.npy')
    np.save(mask_path, struct_mask_np)


    edge_index_chem = data['edge_index_chem'].cpu().numpy()
    w_ij_chem = output['w_ij_chem'].numpy()
    df_edges = pd.DataFrame({
        'Source_Chem_Node_ID': edge_index_chem[0],
        'Target_Voxel_Node_ID': edge_index_chem[1],
        'Bayesian_Weight': w_ij_chem
    })
    edge_csv_path = os.path.join(output_dir, 'chemical_edge_weights.csv')
    df_edges.to_csv(edge_csv_path, index=False)


    h_fused_np = output['h_fused'].cpu().numpy()
    latent_path = os.path.join(output_dir, 'latent_embeddings_h_fused.npy')
    np.save(latent_path, h_fused_np)


if __name__ == '__main__':
    MODEL_PATH = './checkpoints/model_epoch.pth'
    DATA_PATH = './processed_data/physical_graph_data.pt'
    OUTPUT_DIR = './export_for_plotting'
    export_results_and_weights(MODEL_PATH, DATA_PATH, OUTPUT_DIR)