# SINR Prediction in 5G Networks

This repository contains the code used in the study of **SINR prediction in a simulated 5G environment** using machine learning models.

The objective is to predict the **SINR experienced by a UE on a given Physical Resource Block (PRB)** using radio measurements available at the UE side. The work investigates how different feature representations based on **SSB-RSRP** and **CSI-RSRP** measurements influence prediction performance.

Two models are considered in the study:

- **XGBoost**, used as the baseline model due to its robustness on tabular data.
- **Artificial Neural Network (ANN)**, used to evaluate the performance of a deep learning-based predictor.

The experiments mainly focus on **feature engineering**, aiming to determine how signal power and interference structure affect SINR prediction.

---

# Repository Structure

```
SINR_PREDICTION
│
├── experiments
│   ├── feature_eng_ssb
│   │   ├── ann_k_strongest_ssb_rsrps.py
│   │   ├── xgb_k_strongest_ssb_rsrps_with_ids.py
│   │   └── xgb_k_strongest_ssb_rsrps_without_ids.py
│   │
│   └── feature_eng_csi
│       ├── exp1_adding_1824_csi_rs_rsrp.py
│       ├── exp2_adding_k_strongest_csi_rsrp.py
│       ├── exp3_adding_active_csi_rsrp.py
│       ├── exp4_adding_k_active_csi_rsrp.py
│       └── adding_k_active_csi_ann.py
│
├── tuning
│   ├── SSB_eng_tuning_ann.py
│   ├── tuning_exp4.py
│   └── tuning_exp4_ann.py
│
├── models
│   ├── scripts
│   │   ├── best_xgb_prb0.py
│   │   ├── best_ann_prb0.py
│   │   ├── xgb_predictor_all_prbs.py
│   │   └── ann_predictor_all_prbs.py
│   │
│   └── exported_models
│       ├── xgb_prb0_model.json
│       └── ann_prb0_model.h5
│
├── environment.yml
├── README.md
└── .gitignore
```

---

# Folder Description

## experiments/

This directory contains the scripts used to reproduce the **feature engineering experiments** presented in the study.

### feature_eng_ssb/

Experiments related to **SSB-RSRP feature engineering**.

**ann_k_strongest_ssb_rsrps.py**  
Evaluates the impact of selecting the **k strongest SSB-RSRP measurements** using an ANN model.

**xgb_k_strongest_ssb_rsrps_with_ids.py**  
Evaluates SINR prediction using the **k strongest SSB-RSRP measurements while keeping beam IDs** as input features.

**xgb_k_strongest_ssb_rsrps_without_ids.py**  
Evaluates SINR prediction using the **k strongest SSB-RSRP measurements without beam IDs**, allowing the model to rely only on the signal power distribution.

---

### feature_eng_csi/

Experiments related to **CSI-RSRP feature engineering**.

**exp1_adding_1824_csi_rs_rsrp.py**  
Uses the full vector of **1824 CSI-RSRP measurements** as input features.

**exp2_adding_k_strongest_csi_rsrp.py**  
Selects the **k strongest CSI-RSRP measurements** to represent the most significant interference sources.

**exp3_adding_active_csi_rsrp.py**  
Uses all CSI-RSRP measurements while **masking inactive beams**.

**exp4_adding_k_active_csi_rsrp.py**  
Uses the **k strongest active CSI-RSRP measurements**, removing inactive beams and reducing dimensionality.

**adding_k_active_csi_ann.py**  
Reproduces the **EXP4 configuration** using an **ANN model** instead of XGBoost.

---

# tuning/

This directory contains scripts used for **hyperparameter tuning** of the machine learning models.

**SSB_eng_tuning_ann.py**  
Hyperparameter tuning of the **ANN model** for the SSB-RSRP feature engineering experiments.

**tuning_exp4.py**  
Hyperparameter tuning of the **XGBoost model** for the CSI-RSRP feature engineering experiments (EXP4).

**tuning_exp4_ann.py**  
Hyperparameter tuning of the **ANN model** for the CSI-RSRP feature engineering experiments (EXP4).

---

# models/

This directory contains the **training scripts and exported models** used to build the final SINR predictors.

## models/scripts/

Scripts used to **train and evaluate the final predictors**.

**best_xgb_prb0.py**  
Trains the final **XGBoost model for PRB0**, used as the reference baseline.

**best_ann_prb0.py**  
Trains the final **ANN model for PRB0** using the selected feature configuration.

**xgb_predictor_all_prbs.py**  
Evaluates the **XGBoost predictor across all 50 PRBs**.

**ann_predictor_all_prbs.py**  
Evaluates the **ANN predictor across all 50 PRBs**.

---

## models/exported_models/

Contains the **trained models exported after training**.

**xgb_prb0_model.json**  
Final **XGBoost model trained on PRB0**.

**ann_prb0_model.h5**  
Final **ANN model trained on PRB0**.

---

# Environment Setup

The project uses a **Conda environment**.

Create the environment with:

```bash
conda env create -f environment.yml
conda activate sinr_prediction
```

---

# Notes

The datasets used for the experiments are **not included in this repository**.

They correspond to **simulation outputs used to generate the radio measurements used in this study**.