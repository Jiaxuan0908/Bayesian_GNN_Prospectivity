import pandas as pd
import numpy as np
import torch
from scipy.spatial import cKDTree
import os
import time


class PhysicalGraphBuilder:
    def __init__(self, max_search_radius=150.0):

        self.max_radius = max_search_radius

    def load_data(self, known_voxel_path, unknown_voxel_path, chem_path, struct_path):

        df_known = pd.read_csv(known_voxel_path)

        df_unknown = pd.read_csv(unknown_voxel_path)

        if df_unknown.shape[1] == 3:
            df_unknown['Label'] = -1
        else:
            df_unknown.iloc[:, 3] = -1

        self.df_voxel = pd.concat([df_known, df_unknown], ignore_index=True)

        self.df_chem = pd.read_csv(chem_path)
        self.df_struct = pd.read_csv(struct_path)

        self.coords_voxel = self.df_voxel.iloc[:, 0:3].values
        self.labels = self.df_voxel.iloc[:, 3].values

        self.coords_chem = self.df_chem.iloc[:, 0:3].values
        self.feat_chem = self.df_chem.iloc[:, 3:15].values

        self.coords_struct = self.df_struct.iloc[:, 0:3].values
        self.feat_struct = self.df_struct.iloc[:, 3:8].values

    def build_hetero_edges(self):

        start_time = time.time()

        tree_struct = cKDTree(self.coords_struct)

        coords_chem_2d = self.coords_chem[:, :2]
        coords_voxel_2d = self.coords_voxel[:, :2]
        tree_chem_2d = cKDTree(coords_chem_2d)

        voxel_chem_edges, voxel_chem_h_ij = [], []
        voxel_struct_edges, voxel_struct_h_ij = [], []


        chem_neighbors = tree_chem_2d.query_ball_point(coords_voxel_2d, self.max_radius)
        struct_neighbors = tree_struct.query_ball_point(self.coords_voxel, self.max_radius)

        for i, center in enumerate(self.coords_voxel):

            for j in chem_neighbors[i]:
                voxel_chem_edges.append([j, i])

                h_ij = self.coords_chem[j] - center
                voxel_chem_h_ij.append(h_ij)

            for j in struct_neighbors[i]:
                voxel_struct_edges.append([j, i])
                h_ij = self.coords_struct[j] - center
                voxel_struct_h_ij.append(h_ij)

        edge_index_chem = torch.tensor(voxel_chem_edges,
                                       dtype=torch.long).t().contiguous() if voxel_chem_edges else torch.empty((2, 0),
                                                                                                               dtype=torch.long)
        h_ij_chem = torch.tensor(voxel_chem_h_ij, dtype=torch.float32) if voxel_chem_h_ij else torch.empty((0, 3),
                                                                                                           dtype=torch.float32)

        edge_index_struct = torch.tensor(voxel_struct_edges,
                                         dtype=torch.long).t().contiguous() if voxel_struct_edges else torch.empty(
            (2, 0), dtype=torch.long)
        h_ij_struct = torch.tensor(voxel_struct_h_ij, dtype=torch.float32) if voxel_struct_h_ij else torch.empty((0, 3),
                                                                                                                 dtype=torch.float32)

        return {
            'edge_index_chem': edge_index_chem,
            'h_ij_chem': h_ij_chem,
            'edge_index_struct': edge_index_struct,
            'h_ij_struct': h_ij_struct
        }

    def process_and_save(self, save_path='./pre_data/predict_graph_full.pt'):

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        edges_data = self.build_hetero_edges()

        dataset_dict = {
            'y': torch.tensor(self.labels, dtype=torch.long),
            'pos_voxel': torch.tensor(self.coords_voxel, dtype=torch.float32),

            'x_chem': torch.tensor(self.feat_chem, dtype=torch.float32),
            'pos_chem': torch.tensor(self.coords_chem, dtype=torch.float32),

            'x_struct': torch.tensor(self.feat_struct, dtype=torch.float32),
            'pos_struct': torch.tensor(self.coords_struct, dtype=torch.float32),

            **edges_data
        }

        torch.save(dataset_dict, save_path)

        return dataset_dict


if __name__ == "__main__":

    builder = PhysicalGraphBuilder(max_search_radius=150.0)

    known_voxel_file = './known_point.csv'
    unknown_voxel_file = './unknown_point.csv'
    chem_file = './chemistry.csv'
    struct_file = './structure.csv'

    builder.load_data(known_voxel_file, unknown_voxel_file, chem_file, struct_file)

    graph_data = builder.process_and_save('./predict_graph_full.pt')