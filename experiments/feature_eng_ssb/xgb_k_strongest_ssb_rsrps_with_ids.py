import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error
from xgboost import XGBRegressor


# =============================
# Load CSV and preprocess data
# =============================
df = pd.read_csv("simulation_dataset.csv")

# Keep only rows where PRB0 SINR exists
df_clean = df[df["CSI_RS_sinr_ue_to_cell_PRB_0_dB"].notna()]

# Target variable
y = df_clean["CSI_RS_sinr_ue_to_cell_PRB_0_dB"]

# Drop columns we do NOT want
cols_to_drop = (
    ['Episode_index', 'UE_id'] +
    [f"CSI_RS_sinr_ue_to_cell_PRB_{i}_dB" for i in range(50)]
)

X = df_clean.drop(columns=cols_to_drop)


# ==============================================
# Feature engineering on SSB RSRP
# ==============================================

# Select all SSB RSRP columns 
ssb_cols = X.loc[:, "SSB_0_0_RSRP_dBm":].columns
X_ssb = X[ssb_cols].to_numpy()          # (N, K)
X_1 = X.drop(columns=ssb_cols)          # Non-SSB features

# Sort SSBs in ascending order per row
X_ssb_sorted = np.sort(X_ssb, axis=1)


def get_X_2(k):
    """
    Return DataFrame of top-k strongest SSB RSRP values
    """
    topk_values = X_ssb_sorted[:, -k:]

    value_cols = [f"SSB_RSRP_top{i+1}_dBm" for i in range(k)]

    return pd.DataFrame(
        topk_values,
        columns=value_cols,
        index=X.index
    )


# Number of SSBs to test
#Nb_SSB = [1, 5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160, 180, 200, 250, 300, 350, 400, 456]

Nb_SSB = [1, 5, 10, 15, 20, 24, 25, 28, 30, 35, 40, 50, 100, 200, 300,  400, 456]

# Storage
train_rmse_list = []
test_rmse_list = []
SSB_RSRP_features_importances = []


for nb_ssb in Nb_SSB:

    print(f"########## Experiment for number of SSB RSRP = {nb_ssb}")

    # Build feature set
    X_2 = get_X_2(nb_ssb)
    X_new = pd.concat([X_1, X_2], axis=1)

    # ============================
    # Train / Test split
    # ============================
    X_train, X_test, y_train, y_test = train_test_split(
        X_new,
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

    # ============================
    # Feature importances
    # ============================
    importances = pd.Series(
        xgb.feature_importances_,
        index=X_new.columns
    )

    # Aggregate SSB RSRP importances (only top-k SSB features)
    ssb_importance_sum = importances[X_2.columns].sum()
    SSB_RSRP_features_importances.append(ssb_importance_sum)

    # Logs
    #print(f"Finished k={nb_ssb}, train RMSE={train_rmse:.3f}, test RMSE={test_rmse:.3f}")

# =========================
# Printting the best model 
# =========================

best_index = np.argmin(test_rmse_list)

best_k = Nb_SSB[best_index]
best_train_rmse = train_rmse_list[best_index]
best_test_rmse = test_rmse_list[best_index]

print(
    f"Best model obtained for k={best_k}, "
    f"train RMSE={best_train_rmse:.3f}, "
    f"test RMSE={best_test_rmse:.3f}"
)




# =========================
# Plotting results
# =========================

# RMSE plot
plt.figure()

plt.plot(Nb_SSB, test_rmse_list, label="Test RMSE")
plt.xlabel("k")
plt.ylabel("RMSE")
plt.title("Model performance vs number of strongest SSB RSRPs")
plt.legend()
plt.grid(True)

plt.savefig("rmse_vs_k.png", dpi=300, bbox_inches="tight")
plt.close()

# Feature importance plot
plt.figure()
plt.plot(Nb_SSB, SSB_RSRP_features_importances, label="SSB RSRP importance")
plt.xlabel("k")
plt.ylabel("Total importance")
plt.title("Contribution of k strongest SSB RSRPs")
plt.legend()
plt.grid(True)

plt.savefig("ssb_importance_vs_k.png", dpi=300, bbox_inches="tight")
plt.close()
