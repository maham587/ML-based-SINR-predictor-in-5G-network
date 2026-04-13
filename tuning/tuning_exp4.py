import json
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import root_mean_squared_error
from xgboost import XGBRegressor

# =====================================================
# Base dataset preprocessing
# =====================================================

def pre_process_base_features():
    df = pd.read_csv("simulation_dataset.csv")

    df = df[df["CSI_RS_sinr_ue_to_cell_PRB_0_dB"].notna()]
    y = df["CSI_RS_sinr_ue_to_cell_PRB_0_dB"]

    cols_to_drop = (
        [
            "Episode_index",
            "UE_id",
            "Best_serving_cell_ID",
            "Best_serving_SSB_beam_ID",
            "Best_serving_CSI_RS_beam_ID",
        ]
        + [f"CSI_RS_sinr_ue_to_cell_PRB_{i}_dB" for i in range(50)]
    )

    X = df.drop(columns=cols_to_drop)
    return X, y


def split_features(X):
    ssb_cols = X.loc[:, "SSB_0_0_RSRP_dBm":].columns
    X_ssb = X[ssb_cols].to_numpy()
    X_1 = X.drop(columns=ssb_cols)
    X_ssb_sorted = np.sort(X_ssb, axis=1)
    return X_1, X_ssb_sorted


def get_topk_ssb(k, X_ssb_sorted, index):
    topk = X_ssb_sorted[:, -k:]
    cols = [f"SSB_RSRP_top{i+1}_dBm" for i in range(k)]
    return pd.DataFrame(topk, columns=cols, index=index)


def get_X_y_init(k=25):
    # k = number of strongest SSB
    X, y = pre_process_base_features()
    X_1, X_ssb_sorted = split_features(X)
    X_ssb_topk = get_topk_ssb(k, X_ssb_sorted, X.index)
    X_final = pd.concat([X_1, X_ssb_topk], axis=1)
    return X_final, y


# =====================================================
# Active CSI handling
# =====================================================

def to_binary_vector(x, length=1824):
    return np.bincount(x, minlength=length).clip(max=1).astype(np.uint8)


def get_active_csi_index():
    df = pd.read_csv("simulation_dataset.csv")
    df = df[df["CSI_RS_sinr_ue_to_cell_PRB_0_dB"].notna()]

    cols_to_drop = (
        ["UE_id"]
        + [f"CSI_RS_sinr_ue_to_cell_PRB_{i}_dB" for i in range(50)]
    )
    X = df.drop(columns=cols_to_drop)

    episode_sched = (
        X.groupby("Episode_index")["Best_serving_CSI_RS_beam_ID"]
        .apply(to_binary_vector)
    )

    episode_sizes = X["Episode_index"].value_counts().sort_index()
    active_mask = np.repeat(
        np.stack(episode_sched.to_numpy()),
        episode_sizes.to_numpy(),
        axis=0
    )
    return active_mask


def get_X_csi_rsrp(index, k):
    df = pd.read_csv("csi_rsrp_dataset.csv")

    X_csi = df.drop(columns=[
        "Episode_index",
        "UE_id",
        "Best_serving_cell_ID",
        "Best_serving_CSI_RS_beam_ID",
    ])

    X_csi = X_csi.loc[index]
    X_active = X_csi.to_numpy(dtype=np.float32) * get_active_csi_index()

    # push inactive beams to weak end (safe)
    X_active[X_active == 0] = -1e9

    X_sorted = np.sort(X_active, axis=1)
    X_topk = X_sorted[:, -k:]

    return pd.DataFrame(
        X_topk,
        index=index,
        columns=[f"CSI_RSRP_active_top{i+1}_dBm" for i in range(k)]
    )


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    # Load base features ONCE
    X_base, y = get_X_y_init(k=25)

    # Grid
    param_grid = {
        "learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
        "max_depth": [4, 5, 7],
        "n_estimators": [400, 500, 600],
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    k_values = [8, 16, 32, 64, 128, 224]

    for k in k_values:

        print(f"Running k={k}")

        # Build FULL feature matrix for this k
        X_csi = get_X_csi_rsrp(index=X_base.index, k=k)
        X = pd.concat([X_base, X_csi], axis=1)

        # Splitting
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.1,
            shuffle=True,
            random_state=42
        )

        model = XGBRegressor(
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=1,
            random_state=42,
            n_jobs=-1,
        )

        grid = GridSearchCV(
            model,
            param_grid=param_grid,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
            refit=True,
            verbose=0,
        )

        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_

        results = {
            "k": k,
            "best_params": grid.best_params_,
            "cv_rmse": -grid.best_score_,
            "test_rmse": root_mean_squared_error(
                y_test, best_model.predict(X_test)
            ),
        }

        with open(f"results_k_{k}.json", "w") as f:
            json.dump(results, f, indent=2)

        print(f"k={k} done")

    print("All experiments finished.")
