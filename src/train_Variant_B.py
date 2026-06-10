import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
import numpy as np

from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
import csv
import wandb

def standardize_features(x):
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True)
    return (x - mean) / (std + 1e-6)

def calculate_metrics(logits, labels):
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    labels_np = labels.detach().cpu().numpy()
    probs_np = probs.detach().cpu().numpy()
    preds_np = preds.detach().cpu().numpy()

    correct = (preds_np == labels_np).sum()
    acc = correct / len(labels_np) if len(labels_np) > 0 else 0
    try:
        auc = roc_auc_score(labels_np, probs_np)
    except ValueError:
        auc = 0.5

    precision = precision_score(labels_np, preds_np, zero_division=0)
    recall = recall_score(labels_np, preds_np, zero_division=0)
    f1 = f1_score(labels_np, preds_np, zero_division=0)

    return acc, precision, recall, f1, auc


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.6, gamma=2.0, pos_weight=None):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce_with_logits = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')

    def forward(self, inputs, targets):
        bce_loss = self.bce_with_logits(inputs, targets)
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


    def forward(self, h_struct, h_chem):
        tau_moe = 3.0
        g_struct = F.softmax(self.gate_struct(h_struct) / tau_moe, dim=-1)
        g_chem = F.softmax(self.gate_chem(h_chem) / tau_moe, dim=-1)

        out_struct = torch.zeros_like(h_struct)
        out_chem = torch.zeros_like(h_chem)

        for i in range(self.num_experts):
            out_struct += g_struct[:, i].unsqueeze(1) * F.relu(self.struct_experts[i](h_struct))
            out_chem += g_chem[:, i].unsqueeze(1) * F.relu(self.chem_experts[i](h_chem))

        alpha = torch.sigmoid(self.gate_scale(torch.cat([out_struct, out_chem], dim=1)))
        h_fused = alpha * out_struct + (1 - alpha) * out_chem

        struct_mask = torch.ones_like(out_chem)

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

        if self.training and not export_mode:
            drop_prob = 0.15
            mask_c = torch.rand(ei_chem.size(1), device=ei_chem.device) >= drop_prob
            ei_chem, h_chem_vec = ei_chem[:, mask_c], h_chem_vec[mask_c]
            mask_s = torch.rand(ei_struct.size(1), device=ei_struct.device) >= drop_prob
            ei_struct, h_struct_vec = ei_struct[:, mask_s], h_struct_vec[mask_s]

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

def train(resume_checkpoint=None):
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    os.makedirs('./variant_b_runs', exist_ok=True)
    os.makedirs('./variant_b_checkpoints', exist_ok=True)
    data_path = './predict_graph_full.pt'
    data = torch.load(data_path)
    for key, val in data.items():
        if isinstance(val, torch.Tensor):
            data[key] = val.to(device)

    data['x_chem'] = standardize_features(data['x_chem'])
    data['x_struct'] = standardize_features(data['x_struct'])

    valid_indices = torch.where(data['y'] != -1)[0]
    num_valid = valid_indices.size(0)

    shuffled_idx = torch.randperm(num_valid)
    split_idx = int(num_valid * 0.8)

    train_idx = valid_indices[shuffled_idx[:split_idx]]
    val_idx = valid_indices[shuffled_idx[split_idx:]]

    num_unknown = data['y'].size(0) - num_valid


    y_train = data['y'][train_idx]
    num_pos = y_train.sum().item()
    num_neg = len(y_train) - num_pos
    weight_ratio = num_neg / num_pos if num_pos > 0 else 1.0
    pos_weight_val = torch.tensor([weight_ratio]).to(device)


    criterion = FocalLoss(alpha=0.6, gamma=3.0, pos_weight=pos_weight_val)
    model = BayesianPhysicsGNN(chem_in=12, struct_in=5, hidden_dim=256, num_experts=4).to(device)

    optimizer = torch.optim.Adam([
        {'params': model.classifier.parameters(), 'lr': 5e-4, 'weight_decay': 1e-4},
        {'params': model.moe_fusion.parameters(), 'lr': 5e-4, 'weight_decay': 1e-4},
        {'params': model.conv_chem.lin.parameters(), 'lr': 5e-4, 'weight_decay': 1e-4},
        {'params': model.conv_struct.lin.parameters(), 'lr': 5e-4, 'weight_decay': 1e-4},
        {'params': model.conv_chem.omega_raw, 'lr': 1e-3},
        {'params': model.conv_chem.delta, 'lr': 1e-3},
        {'params': model.conv_chem.tau, 'lr': 1e-3},
        {'params': model.conv_struct.omega_raw, 'lr': 1e-3},
        {'params': model.conv_struct.tau, 'lr': 1e-3}
    ])

    epochs = 3000
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=50, min_lr=1e-6
    )

    start_epoch = 0
    run_id = f'bayesian_gnn_variant_b_{int(time.time())}'

    if resume_checkpoint and os.path.exists(resume_checkpoint):

        checkpoint = torch.load(resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        if 'run_id' in checkpoint:
            run_id = checkpoint['run_id']
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])


    wandb.init(project="Xiadian_3D_MPM", name="Variant_B_NoStructuralGating")

    best_val_auc = 0.0
    best_metrics_dict = {}

    for epoch in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data)

        loss_train = criterion(out[train_idx], data['y'][train_idx].float())

        acc_train, prec_train, rec_train, f1_train, auc_train = calculate_metrics(out[train_idx], data['y'][train_idx])

        loss_train.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out_val = model(data)
            loss_val = criterion(out_val[val_idx], data['y'][val_idx].float())

            acc_val, prec_val, rec_val, f1_val, auc_val = calculate_metrics(out_val[val_idx], data['y'][val_idx])

        scheduler.step(auc_val)

        if auc_val > best_val_auc:
            best_val_auc = auc_val
            best_metrics_dict = {
                'Method': 'Variant B',
                'Accuracy': f"{acc_val:.4f}",
                'Precision': f"{prec_val:.4f}",
                'Recall': f"{rec_val:.4f}",
                'F1 Score': f"{f1_val:.4f}",
                'AUC': f"{auc_val:.4f}"
            }

        learned_delta = model.conv_chem.delta.detach().cpu().numpy()
        delta_x_meters = learned_delta[0] * 1000
        delta_y_meters = learned_delta[1] * 1000
        delta_z_meters = learned_delta[2] * 1000
        omega_chem_trace = torch.trace(torch.mm(model.conv_chem.omega_raw.t(), model.conv_chem.omega_raw)).item()
        tau_chem = F.softplus(model.conv_chem.tau).item()
        current_lr = optimizer.param_groups[0]['lr']

        wandb.log({
            "Loss/Train": loss_train.item(),
            "Loss/Validation": loss_val.item(),
            "Metrics/AUC_Train": auc_train,
            "Metrics/AUC_Validation": auc_val,
            "Metrics/Accuracy_Validation": acc_val,
            "HyperParams/LearningRate": current_lr,
            "Physics_Delta/X_offset_meters": delta_x_meters,
            "Physics_Delta/Y_offset_meters": delta_y_meters,
            "Physics_Delta/Z_offset_meters": delta_z_meters,
            "Physics_Omega/Trace_Chem": omega_chem_trace,
            "Physics_Tau/Chem_Temperature": tau_chem
        }, step=epoch)

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1:04d} | LR {current_lr:.6f} | Train Loss {loss_train.item():.4f} AUC {auc_train:.4f} | "
                f"Val Loss {loss_val.item():.4f} AUC {auc_val:.4f} | Variant B | Delta_Z {delta_z_meters:.1f}m")

        if (epoch + 1) % 500 == 0 or (epoch + 1) == epochs:
            checkpoint_path = f'./variant_b_checkpoints/model_epoch_{epoch:04d}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'run_id': run_id
            }, checkpoint_path)

    wandb.finish()

    csv_file = 'ablation_B_results.csv'
    file_exists = os.path.isfile(csv_file)

    with open(csv_file, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['Method', 'Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC'])
        if not file_exists:
            writer.writeheader()
        if best_metrics_dict:
            writer.writerow(best_metrics_dict)



if __name__ == '__main__':
    train()