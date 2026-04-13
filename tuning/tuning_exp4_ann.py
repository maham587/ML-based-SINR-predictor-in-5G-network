import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import tensorflow as tf
import pandas as pd
import numpy as np
import random

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping


# =====================================================
# Reproducibility
# =====================================================

seed = 42
tf.random.set_seed(seed)
np.random.seed(seed)
random.seed(seed)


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

    grouped = df.groupby("Episode_index")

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

    df = pd.read_csv("csi_rsrp_dataset.csv")

    X_csi = df.drop(columns=[
        "Episode_index",
        "UE_id",
        "Best_serving_cell_ID",
        "Best_serving_CSI_RS_beam_ID",
    ])

    X_csi = X_csi.loc[index].to_numpy(dtype=np.float32)
    mask = get_active_csi_index()

    X_csi[mask == 0] = -1e9

    X_sorted = np.sort(X_csi, axis=1)
    X_topk = X_sorted[:, -k:]

    return pd.DataFrame(
        X_topk,
        index=index,
        columns=[f"CSI_RSRP_active_top{i+1}_dBm" for i in range(k)]
    )


# =====================================================
# Train / Validation / Test Split
# =====================================================

print("Loading started ...")

CSI_TOPK = 32

X_base, y = get_X_y_init(k=25)
X_csi_224 = get_X_csi_rsrp(index=X_base.index, k=CSI_TOPK)

X = pd.concat([X_base, X_csi_224], axis=1)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

print("Loading ended ...")

# =====================================================
# RMSE function
# =====================================================

def root_mean_squared_error(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


# =====================================================
# Architecture generator
# =====================================================

def get_archs():
    capacities = [
        [256],
        [256, 128],
        [64, 32],
        [256, 128, 64],
        [50, 50, 50]
    ]

    learning_rates = [1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]

    return [{"capacity": c, "eta": eta}
            for c in capacities
            for eta in learning_rates]


# =====================================================
# Model builder
# =====================================================

def build_model(arch, input_dim):

    model = Sequential()
    model.add(Input(shape=(input_dim,)))

    for neurons in arch["capacity"]:
        model.add(Dense(neurons, activation="relu"))

    model.add(Dense(1))

    optimizer = Adam(learning_rate=arch["eta"])

    model.compile(
        optimizer=optimizer,
        loss='mse',
        metrics=[tf.keras.metrics.RootMeanSquaredError(name='rmse')]
    )

    return model

# =====================================================
# Hyperparameter Tuning Loop
# =====================================================

archs = get_archs()

best_val_rmse = float("inf")
best_model = None
best_arch = None

for arch in archs:

    print(
    f"Tuning starts for "
    f"arch={arch['capacity']} | "
    f"eta={arch['eta']:.0e}"
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=25,
        restore_best_weights=True,
        verbose = 1,
    )

    model = build_model(arch, X_train.shape[1])

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=150,
        batch_size=2048,
        callbacks=[early_stop],
        verbose=0
    )

    train_pred = model.predict(X_train, verbose=0).ravel()
    val_pred   = model.predict(X_val, verbose=0).ravel()

    train_rmse = root_mean_squared_error(y_train, train_pred)
    val_rmse   = root_mean_squared_error(y_val, val_pred)

    print(
        f"arch={arch['capacity']} | "
        f"eta={arch['eta']:.0e} | "
        f"Train RMSE={train_rmse:.4f} | "
        f"Val RMSE={val_rmse:.4f}"
    )

    if val_rmse < best_val_rmse:
        best_val_rmse = val_rmse
        best_model = model
        best_arch = arch


# =====================================================
# Final Test Evaluation (ONLY ONCE)
# =====================================================

test_pred = best_model.predict(X_test, verbose=0).ravel()
test_rmse = root_mean_squared_error(y_test, test_pred)

print("\n====================================")
print("Best Architecture Found:")
print(best_arch)
print(f"Best Validation RMSE: {best_val_rmse:.4f}")
print(f"Final Test RMSE: {test_rmse:.4f}")
print("====================================")
