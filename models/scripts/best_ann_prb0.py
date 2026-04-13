import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Use GPU 0

import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping


# =====================================================
# Load datasets
# =====================================================

df_sim = pd.read_csv("./data/simulation_dataset.csv")
df_csi = pd.read_csv("./data/csi_rsrp_dataset.csv")


# =====================================================
# Base dataset preprocessing
# =====================================================

def pre_process_base_features(prb):

    df = df_sim[df_sim[f"CSI_RS_sinr_ue_to_cell_PRB_{prb}_dB"].notna()]

    y = df[f"CSI_RS_sinr_ue_to_cell_PRB_{prb}_dB"]

    cols_to_drop = (
        [
            "Episode_index",
            "UE_id",
            "Best_serving_cell_ID",
            "Best_serving_SSB_beam_ID",
            "Best_serving_CSI_RS_beam_ID",
        ]
        + [f"CSI_RS_sinr_ue_to_cell_PRB_{j}_dB" for j in range(50)]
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


def get_X_y_init(prb, k=25):

    X, y = pre_process_base_features(prb)

    X_1, X_ssb_sorted = split_features(X)

    X_ssb_topk = get_topk_ssb(k, X_ssb_sorted, X.index)

    X_final = pd.concat([X_1, X_ssb_topk], axis=1)

    return X_final, y


# =====================================================
# Active CSI handling
# =====================================================

def to_binary_vector(x, length=1824):

    return np.bincount(x, minlength=length).clip(max=1).astype(np.uint8)


def get_active_csi_index(prb):

    df = df_sim[df_sim[f"CSI_RS_sinr_ue_to_cell_PRB_{prb}_dB"].notna()]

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


def get_X_csi_rsrp(index, prb, k=32):

    X_csi = df_csi.drop(columns=[
        "Episode_index",
        "UE_id",
        "Best_serving_cell_ID",
        "Best_serving_CSI_RS_beam_ID",
    ])

    X_csi = X_csi.loc[index].to_numpy(dtype=np.float32)

    mask = get_active_csi_index(prb)

    X_csi[mask == 0] = -1e9

    X_sorted = np.sort(X_csi, axis=1)

    X_topk = X_sorted[:, -k:]

    return pd.DataFrame(
        X_topk,
        index=index,
        columns=[f"CSI_RSRP_active_top{j+1}_dBm" for j in range(k)]
    )


def get_X_y_for_PRB(prb):

    X_base, y = get_X_y_init(prb, k=25)

    X_csi_32 = get_X_csi_rsrp(index=X_base.index, prb=prb, k=32)

    X = pd.concat([X_base, X_csi_32], axis=1)

    return X, y


# =====================================================
# Training for PRB0
# =====================================================

PRB = 0

print(f"Training ANN predictor for PRB {PRB}")

X, y = get_X_y_for_PRB(PRB)


# =====================================================
# Train / Validation / Test split
# =====================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)


# =====================================================
# Scaling
# =====================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)


# =====================================================
# Early stopping
# =====================================================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=25,
    restore_best_weights=True,
    verbose=1
)


# =====================================================
# Model definition
# =====================================================

model = Sequential([
    Dense(256, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(1)
])


# =====================================================
# Compile
# =====================================================

optimizer = Adam(learning_rate=0.001)

model.compile(
    optimizer=optimizer,
    loss='mse',
    metrics=[tf.keras.metrics.RootMeanSquaredError(name='rmse')]
)


# =====================================================
# Training
# =====================================================

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=150,
    batch_size=2048,
    callbacks=[early_stop],
    verbose=1
)


# =====================================================
# Evaluation
# =====================================================

train_pred = model.predict(X_train, verbose=0)
test_pred  = model.predict(X_test, verbose=0)

train_rmse = np.sqrt(np.mean((y_train - train_pred.flatten())**2))
test_rmse  = np.sqrt(np.mean((y_test - test_pred.flatten())**2))


print("\nFinal ANN performance (PRB0)")
print(f"Train RMSE : {train_rmse:.4f}")
print(f"Test RMSE  : {test_rmse:.4f}")

model.save("ann_prb0_model.h5")
