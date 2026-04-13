import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_error
import matplotlib.pyplot as plt


# ====================================
# Base dataset preprocessing
# ====================================

def pre_process_base_features():
    df1 = pd.read_csv("simulation_dataset.csv")

    # Keep only rows where target exists
    df_clean = df1[df1["CSI_RS_sinr_ue_to_cell_PRB_0_dB"].notna()]

    y = df_clean["CSI_RS_sinr_ue_to_cell_PRB_0_dB"]

    cols_to_drop = (
        ["Episode_index", "UE_id", "Best_serving_cell_ID", "Best_serving_SSB_beam_ID", "Best_serving_CSI_RS_beam_ID"] +
        [f"CSI_RS_sinr_ue_to_cell_PRB_{i}_dB" for i in range(50)]
    )

    X = df_clean.drop(columns=cols_to_drop)
    return X, y


def split_features(X):
    ssb_cols = X.loc[:, "SSB_0_0_RSRP_dBm":].columns

    X_ssb = X[ssb_cols].to_numpy()
    X_1 = X.drop(columns=ssb_cols)

    X_ssb_sorted = np.sort(X_ssb, axis=1)
    return X_1, X_ssb_sorted


def get_topk_ssb(k, X_ssb_sorted, index):
    topk_values = X_ssb_sorted[:, -k:]
    cols = [f"SSB_RSRP_top{i+1}_dBm" for i in range(k)]
    return pd.DataFrame(topk_values, columns=cols, index=index)


def get_X_y_init(k=25):
    X, y = pre_process_base_features()
    X_1, X_ssb_sorted = split_features(X)

    X_ssb_topk = get_topk_ssb(k, X_ssb_sorted, X.index)
    X_final = pd.concat([X_1, X_ssb_topk], axis=1)

    return X_final, y

# Number of SSBs to test
#Nb_SSB = [1, 5, 10, 15, 20, 24, 25, 28, 30, 35, 40, 50, 100, 200, 300,  400, 456]

Nb_SSB = [15, 20, 25, 30, 35, 40, 50, 100, 200, 300, 400, 456]

# Storage
train_rmse_list = []
test_rmse_list = []
SSB_RSRP_features_importances = []

for k in Nb_SSB:

    print(f"########## Experiment for number of SSB RSRP = {k}")

    # Build feature set
    X, y = get_X_y_init(k)

    # ============================
    # Train / Test split
    # ============================
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        shuffle=True,
        random_state=42
    )

    # ============================
    # XGBoost model
    # ============================
    xgb = XGBRegressor(
        n_estimators=600,
        max_depth=7,
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=1,
        random_state=42,
        n_jobs=-1,
    )

    xgb.fit(X_train, y_train)

    # ============================
    # Evaluation
    # ============================
    y_train_pred = xgb.predict(X_train)
    y_test_pred = xgb.predict(X_test)

    train_rmse = root_mean_squared_error(y_train, y_train_pred)
    test_rmse = root_mean_squared_error(y_test, y_test_pred)

    train_rmse_list.append(train_rmse)
    test_rmse_list.append(test_rmse)
    print(
    f"k={k}, "
    f"train RMSE ={train_rmse:.4f}, "
    f"test RMSE ={test_rmse:.4f}"
    )

# =========================
# Printting the best model 
# =========================

best_index = np.argmin(test_rmse_list)

best_k = Nb_SSB[best_index]
best_train_rmse = train_rmse_list[best_index]
best_test_rmse = test_rmse_list[best_index]
 

print(
    f"Best model obtained for k={best_k}, "
    f"train RMSE={best_train_rmse:.4f}, "
    f"test RMSE={best_test_rmse:.4f}"
)

# =========================
# Plotting results
# =========================

# RMSE plot
plt.figure()
 
plt.plot(Nb_SSB, test_rmse_list, label="Test RMSE")
plt.xlabel("k")
plt.ylabel("RMSE")
plt.title("RMSE & k")
plt.legend()
plt.grid(True)

plt.savefig("rmse_vs_k.png", dpi=300, bbox_inches="tight")
plt.close()