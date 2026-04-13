"""
This module preprocesses two datasets:

1) Base dataset containing SSB RSRP features
2) CSI-RSRP dataset containing per-beam CSI measurements

The experiment evaluates model performance by progressively increasing
the number of strongest CSI RSRP features (top-k, sorted descending).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_error


#====================================
# Process the base data set and get
# X, y
#====================================

def pre_process_base_features():

    # Load base data set
    df1 = pd.read_csv("simulation_dataset.csv")

    # Keep only rows where PRB0 SINR exists
    df_clean = df1[df1["CSI_RS_sinr_ue_to_cell_PRB_0_dB"].notna()]

    # Target variable
    y = df_clean["CSI_RS_sinr_ue_to_cell_PRB_0_dB"]

    # Drop columns we do NOT want
    cols_to_drop = (
        ["Episode_index", "UE_id"] +
        [f"CSI_RS_sinr_ue_to_cell_PRB_{i}_dB" for i in range(50)]
    )

    X = df_clean.drop(columns=cols_to_drop)

    return X, y

def split_features(X):

    # Select all SSB RSRP columns 
    ssb_cols = X.loc[:, "SSB_0_0_RSRP_dBm":].columns
    X_ssb = X[ssb_cols].to_numpy()      # (N, K)
    X_1 = X.drop(columns=ssb_cols)      # Non-SSB features
    # Sort SSBs in ascending order per row
    X_ssb_sorted = np.sort(X_ssb, axis=1)
    return X_1, X_ssb_sorted


def get_X_2(k, X_ssb_sorted, index):

    """
    Return DataFrame of top-k strongest SSB RSRP values
    """
    
    topk_values = X_ssb_sorted[:, -k:]
    value_cols = [f"SSB_RSRP_top{i+1}_dBm" for i in range(k)]

    return pd.DataFrame(
        topk_values,
        columns=value_cols,
        index=index
    )


def re_build_feature_set(X_1, X_ssb_sorted, index, k):
    X_2 = get_X_2(k, X_ssb_sorted, index)
    return pd.concat([X_1, X_2], axis=1)


def get_X_y_init(k=25):
    """
    Public API: returns final feature matrix X and target y
    """
    X, y = pre_process_base_features()
    X_1, X_ssb_sorted = split_features(X)
    X_final = re_build_feature_set(
        X_1=X_1,
        X_ssb_sorted=X_ssb_sorted,
        index=X.index,
        k=k
    )
    return X_final, y


# ====================================
# CSI RSRP preprocessing
# ====================================

def get_X_csi_rsrp(index):
    df2 = pd.read_csv("csi_rsrp_dataset.csv")

    columns_to_remove = [
        "Episode_index",
        "UE_id",
        "Best_serving_cell_ID",
        "Best_serving_CSI_RS_beam_ID",
    ]

    X_csi = df2.drop(columns=columns_to_remove)

    # align rows explicitly
    X_csi = X_csi.loc[index]

    # sort CSI RSRP in DESCENDING order (strongest first)
    X_csi_sorted = np.sort(X_csi.to_numpy(), axis=1)[:, ::-1]

    X_csi_sorted = pd.DataFrame(
        X_csi_sorted,
        index=X_csi.index,
        columns=X_csi.columns
    )

    return X_csi_sorted

# ====================================
# Experiment: sweep top-k CSI features
# ====================================

K_VALUES = np.arange(32, 1825, 32)

train_rmse_list = []
test_rmse_list = []

X_base, y = get_X_y_init(k=25)
X_csi = get_X_csi_rsrp(index=X_base.index)

for k in K_VALUES:

    # select top-k strongest CSI RSRP
    X_k_csi = X_csi.iloc[:, :k]

    # concatenate base + CSI
    X = pd.concat([X_base, X_k_csi], axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        shuffle=True,
        random_state=42
    )

    xgb = XGBRegressor(
        n_estimators=484,
        max_depth=7,
        learning_rate=0.2,
        min_child_weight=5,
        subsample=0.886,
        colsample_bytree=0.814,
        random_state=42,
        n_jobs=-1,
    )

    xgb.fit(X_train, y_train)
 
    train_rmse = root_mean_squared_error(
        y_train, xgb.predict(X_train)
    )
    test_rmse = root_mean_squared_error(
        y_test, xgb.predict(X_test)
    )

    train_rmse_list.append(train_rmse)
    test_rmse_list.append(test_rmse)

    print(f"k={k:4d} | train RMSE={train_rmse:.4f} | test RMSE={test_rmse:.4f}")


# ====================================
# Best k
# ====================================

best_idx = np.argmin(test_rmse_list)
best_k = K_VALUES[best_idx]
best_rmse = test_rmse_list[best_idx]

print("\nBest configuration:")
print(f"Best k = {best_k}")
print(f"Best test RMSE = {best_rmse:.4f}")


# ====================================
# Plot k & rmse
# ====================================

plt.figure()
plt.plot(K_VALUES, train_rmse_list, label="Train RMSE")
plt.plot(K_VALUES, test_rmse_list, label="Test RMSE")

plt.axvline(
    best_k,
    linestyle="--",
    label=f"Best k = {best_k}"
)

plt.xlabel("Number of CSI RSRP features (k)")
plt.ylabel("RMSE")
plt.title("RMSE vs Number of CSI RSRP Features")
plt.legend()
plt.grid(True)
 
plt.savefig("RMSE_vs_Number_of_CSI_RSRP_Features.png")

plt.show()
