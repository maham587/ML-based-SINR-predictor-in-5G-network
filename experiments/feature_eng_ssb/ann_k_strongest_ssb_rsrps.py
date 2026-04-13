import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 

import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# =====================================================
# Reproducibility
# =====================================================

np.random.seed(42)
tf.random.set_seed(42)

# =====================================================
# Base dataset preprocessing
# =====================================================

def pre_process_base_features():

    df = pd.read_csv("simulation_dataset.csv")
    df = df[df["CSI_RS_sinr_ue_to_cell_PRB_0_dB"].notna()]

    y = df["CSI_RS_sinr_ue_to_cell_PRB_0_dB"]

    cols_to_drop = (
        ["Episode_index", "UE_id",
         "Best_serving_cell_ID",
         "Best_serving_SSB_beam_ID",
         "Best_serving_CSI_RS_beam_ID"]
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

X_full, y_full = pre_process_base_features()
X_1, X_ssb_sorted = split_features(X_full)

def get_X_y_init(k):
    X_ssb_topk = get_topk_ssb(k, X_ssb_sorted, X_full.index)
    X_final = pd.concat([X_1, X_ssb_topk], axis=1)
    return X_final, y_full

# =====================================================
# Experiments
# =====================================================

Nb_SSB = [15, 20, 25, 30, 35, 40, 50, 100, 200, 300, 400, 456]

train_rmse_list = []
test_rmse_list = []

for k in Nb_SSB:
    
    print(f"########## Experiment for number of SSB RSRP = {k}")

    X, y = get_X_y_init(k)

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

    # ============================
    # Evaluation
    # ============================

    train_pred = model.predict(X_train, verbose=0)
    test_pred  = model.predict(X_test, verbose=0)

    train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
    test_rmse  = np.sqrt(mean_squared_error(y_test, test_pred))

    train_rmse_list.append(train_rmse)
    test_rmse_list.append(test_rmse)

    print(
        f"k={k} | "
        f"train RMSE={train_rmse:.4f} | "
        f"test RMSE={test_rmse:.4f}"
    )
# =====================================================
# Best model
# =====================================================

best_index = np.argmin(test_rmse_list)
best_k = Nb_SSB[best_index]

print(
    f"\nBest model obtained for k={best_k} | "
    f"Test RMSE={test_rmse_list[best_index]:.4f}"
)

# =====================================================
# Plot
# =====================================================

plt.figure(figsize=(6,4))
plt.plot(Nb_SSB, test_rmse_list, marker='o', linewidth=2)
plt.xlabel("Number of strongest SSB RSRP features (k)")
plt.ylabel("Test RMSE (dB)")
plt.title("ANN: Test RMSE vs k")
plt.grid(True)
plt.tight_layout()
plt.savefig("ANN_rmse_vs_k.png", dpi=300)
plt.show()


