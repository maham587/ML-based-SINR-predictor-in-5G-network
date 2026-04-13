import pandas as pd
import numpy as np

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
# Active CSI handling (index-safe)
# ====================================

def to_binary_vector(x, length=1824):

    """
    Build binary mask of active CSI beams for one episode.
    """
    
    return np.bincount(x, minlength=length).clip(max=1).astype(np.uint8)


def get_active_csi_index():

    df = pd.read_csv("simulation_dataset.csv")

    # Same filtering as base dataset (index preserved)
    df = df[df["CSI_RS_sinr_ue_to_cell_PRB_0_dB"].notna()]

    cols_to_drop = (
        ["UE_id"] +
        [f"CSI_RS_sinr_ue_to_cell_PRB_{i}_dB" for i in range(50)]
    )

    X = df.drop(columns=cols_to_drop)

    # One scheduling mask per episode
    episode_scheduling = (
        X.groupby("Episode_index")["Best_serving_CSI_RS_beam_ID"]
        .apply(to_binary_vector)
    )

    episode_sizes = X["Episode_index"].value_counts().sort_index()

    # Safety check
    assert (episode_scheduling.index == episode_sizes.index).all()

    # Repeat episode mask for each UE in that episode
    active_mask = np.repeat(
        np.stack(episode_scheduling.to_numpy()),
        episode_sizes.to_numpy(),
        axis=0
    )

    return active_mask


def get_X_csi_rsrp(index):

    df2 = pd.read_csv("csi_rsrp_dataset.csv")

    X_csi = df2.drop(columns=[
        "Episode_index",
        "UE_id",
        "Best_serving_cell_ID",
        "Best_serving_CSI_RS_beam_ID",
    ])

    # Align rows using preserved index
    X_csi = X_csi.loc[index]

    active_mask = get_active_csi_index()

    X_active = X_csi.to_numpy(dtype=np.float32) * active_mask

    return pd.DataFrame(
        X_active,
        index=X_csi.index,
        columns=X_csi.columns
    )

# ====================================
# Final dataset
# ====================================

def get_X_y_with_csi(k=25):

    X_base, y = get_X_y_init(k)
    X_csi = get_X_csi_rsrp(index=X_base.index)
    X = pd.concat([X_base, X_csi], axis=1)
    return X, y

# ====================================
# Training & evaluation
# ====================================

X, y = get_X_y_with_csi(k=25)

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

train_rmse = root_mean_squared_error(y_train, xgb.predict(X_train))
test_rmse = root_mean_squared_error(y_test, xgb.predict(X_test))

print(f"Train RMSE: {train_rmse:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")



