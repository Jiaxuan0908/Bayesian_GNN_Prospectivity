# 3D Mineral Prospectivity Modeling via a Novel Data Driven and Knowledge Driven Bayesian Graph Network Approach

This repository contains the official source code for our paper on three dimensional mineral prospectivity modeling and geochemical anomaly extraction using a novel data driven and knowledge driven Bayesian Graph Network approach.

### Environment Setup

The required Python packages are listed in the `requirements.txt` file.

**Important Note:** Core deep learning libraries such as PyTorch and specialized graph computation libraries usually require specific versions matching your local CUDA drivers. Therefore please do not simply run `pip install -r requirements.txt`. We highly recommend installing PyTorch and your corresponding graph network library manually from their official websites according to your specific hardware environment and then installing the remaining regular packages.

### Data Availability Statement

Due to strict confidentiality agreements regarding the deep geological exploration data the `data` folder provided in this repository only contains structural format demonstrations (dummy data).

These sample files are provided solely to illustrate the input data formats and structures required by the model. The codes cannot be executed directly with these sample files to reproduce the results. For detailed descriptions of the original geological and geochemical datasets please refer to the corresponding sections in our published paper.

### Code Structure

This repository provides the core implementation of our framework. The specific functions of the uploaded scripts are as follows:

* `data_preprocessing.py`: Script for loading raw spatial data normalizing heterogeneous features and constructing the cross dimensional structural graph.
* `train_Bayesian_GNN.py`: The core implementation and training script for the proposed data driven and knowledge driven Bayesian Graph Network capturing the fluid dynamic mechanisms.
* `train_Variant_A.py` & `train_Variant_B.py`: Training scripts for the ablation study variants designed to validate the necessity of specific network modules.
* `reverse_Mapping_to_Fault.py`: Specialized script for quantitatively mapping surface geochemical anomalies back to the discrete deep structural fault plane to resolve spatial decoupling.
* `predict_and_export.py`: Execution script for conducting spatial inference using the fully trained primary model and exporting the final three dimensional mineral prospectivity results.
* `predict_Variant_A.py` & `predict_Variant_B.py`: Inference and spatial prediction scripts for the corresponding ablation variants.
