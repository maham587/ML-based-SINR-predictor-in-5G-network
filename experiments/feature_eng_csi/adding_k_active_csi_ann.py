import pandas as pd
import numpy as np



# sklearn library
from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import StandardScaler

# tenssorflow library
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2" 
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

import random 

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

# ====================================
# Base dataset preprocessing
# ====================================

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
        [
            "UE_id",
            "Best_serving_cell_ID",
            "Best_serving_SSB_beam_ID"
        ]
        + [f"CSI_RS_sinr_ue_to_cell_PRB_{i}_dB" for i in range(50)]
    )

    X = df.drop(columns=cols_to_drop)

    grouped = X.groupby("Episode_index")

    episode_sched = (
        grouped["Best_serving_CSI_RS_beam_ID"]
        .apply(to_binary_vector)
        .sort_index()
    )

    episode_sizes = grouped.size().sort_index()

    active_mask = np.repeat(
        np.stack(episode_sched.to_numpy()),
        episode_sizes.to_numpy(),
        axis=0
    )
    return active_mask

def get_X_csi_rsrp(index, k):

    # Exactly the continuity of the base data set row per row 

    df = pd.read_csv("csi_rsrp_dataset.csv")

    X_csi = df.drop(columns=[
        "Episode_index",
        "UE_id",
        "Best_serving_cell_ID",
        "Best_serving_CSI_RS_beam_ID",
    ])

    X_csi = X_csi.loc[index].to_numpy(dtype=np.float32)
    mask = get_active_csi_index()

    X_csi[mask == 0] = -1e9  # push inactive beams to very weak

    X_sorted = np.sort(X_csi, axis=1)
    X_topk = X_sorted[:, -k:]

    return pd.DataFrame(
        X_topk,
        index=index,
        columns=[f"CSI_RSRP_active_top{i+1}_dBm" for i in range(k)]
    )

# ====================================
# EXP4: k strongest active CSI-RSRP
# ====================================

X_base, y = get_X_y_init(k=25)
X_csi_224 = get_X_csi_rsrp(index=X_base.index, k=224)

def get_X_with_k_active_csi(k_active_csi):
    X_k = X_csi_224.iloc[:, -k_active_csi:]
    return pd.concat([X_base, X_k], axis=1)


K_VALUES = [8, 16, 32, 40, 48, 56, 64, 72, 80, 128, 224]


# ====================================
# Training & evaluation
# ====================================

train_rmse_list = []
test_rmse_list = []

for k in K_VALUES:
    print(f"processing start for k = {k}")
    X = get_X_with_k_active_csi(k)

    X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )

    # ====================================
    # Scaling  
    # ====================================

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # ====================================
    # Early Stopping
    # ====================================

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=25,
        restore_best_weights=True,
        verbose=1

    )

    # ====================================
    # Model Definition
    #Best Architecture Found:
    #{'capacity': [256, 128, 64], 'eta': 0.001}
    #Best Validation RMSE: 1.4767
    #Final Test RMSE: 1.4652
    # ====================================

    model = Sequential([
        Dense(256, activation='relu', input_shape=(X_train.shape[1],)),
        Dense(128, activation='relu'),
        Dense(64, activation='relu'),
        Dense(1)
    ])

    # ====================================
    # Compile
    # ====================================

    optimizer = Adam(learning_rate=0.001)

    model.compile(
        optimizer=optimizer,
        loss='mse',
        metrics=[tf.keras.metrics.RootMeanSquaredError(name='rmse')]
    )

    # ====================================
    # Training
    # ====================================

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=150,
        batch_size=2048,
        callbacks=[early_stop],
        verbose=0
    )

    # ====================================
    # Evaluation
    # ====================================

    train_pred = model.predict(X_train, verbose=0)
    test_pred  = model.predict(X_test, verbose=0)

    train_rmse = np.sqrt(np.mean((y_train - train_pred.flatten())**2))
    test_rmse  = np.sqrt(np.mean((y_test - test_pred.flatten())**2))

    print(
    f"k = {k} | "
    f"Train RMSE = {train_rmse:.4f} | "
    f"Test RMSE = {test_rmse:.4f}"
    )


