import sys
import time
import numpy as np
import pandas as pd
import torch

def load_and_normalize_csv(csv_path: str):
    # Lee el CSV detectando automáticamente ',' o ';'
    df = pd.read_csv(csv_path, sep=None, engine="python")
    
    # Conserva únicamente columnas numéricas (igual que en TypeScript)
    df_num = df.select_dtypes(include=[np.number]).dropna()
    
    if df_num.shape[1] < 2:
        raise ValueError("El CSV debe tener al menos 2 columnas numéricas (X e y).")

    data = df_num.to_numpy(dtype=np.float32)
    X_raw = data[:, :-1]
    y_raw = data[:, -1]

    # Normalización Z-score en X
    mean_X = np.mean(X_raw, axis=0)
    std_X = np.std(X_raw, axis=0)
    std_X[std_X == 0] = 1.0
    X_norm = (X_raw - mean_X) / std_X

    # Agregar columna de sesgo (bias = 1.0) al inicio
    m = X_norm.shape[0]
    bias = np.ones((m, 1), dtype=np.float32)
    X = np.hstack([bias, X_norm])

    # Normalización Z-score en y
    mean_y = np.mean(y_raw)
    std_y = np.std(y_raw) or 1.0
    y = ((y_raw - mean_y) / std_y).reshape(-1, 1)

    return X, y, m, X.shape[1]

def compute_metrics(X: np.ndarray, y: np.ndarray, theta: np.ndarray):
    preds = X @ theta
    ss_res = np.sum((y - preds) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    mse = ss_res / len(y)
    r2 = 1.0 - (ss_res / ss_tot)
    return float(mse), float(r2)

def run_benchmark(csv_path: str, alpha: float = 0.005, epochs: int = 2000):
    X_np, y_np, m, n = load_and_normalize_csv(csv_path)
    print(f"=== BENCHMARK PYTHON (N = {m:,}, D = {n}, Épocas = {epochs}) ===\n")

    # ---------------------------------------------------------
    # 1. NumPy (CPU Vectorizado)
    # ---------------------------------------------------------
    theta_np = np.zeros((n, 1), dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(epochs):
        err = (X_np @ theta_np) - y_np
        grad = (X_np.T @ err) / m
        theta_np -= alpha * grad
    np_total_ms = (time.perf_counter() - t0) * 1000.0
    np_mse, np_r2 = compute_metrics(X_np, y_np, theta_np)

    print("[1] Python - NumPy (CPU)")
    print(f"- Entrenamiento Total : {np_total_ms:.2f} ms ({np_total_ms / epochs:.4f} ms/época)")
    print(f"- MSE Final           : {np_mse:.6e}")
    print(f"- R² Final            : {np_r2:.6f}\n")

    # ---------------------------------------------------------
    # 2. PyTorch (GPU CUDA si existe, si no CPU nativo)
    # ---------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    t_h2d_0 = time.perf_counter()
    X_t = torch.tensor(X_np, device=device)
    y_t = torch.tensor(y_np, device=device)
    theta_t = torch.zeros((n, 1), dtype=torch.float32, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    h2d_ms = (time.perf_counter() - t_h2d_0) * 1000.0

    # Calentamiento (warm-up) para inicializar kernels de PyTorch
    for _ in range(5):
        _ = X_t @ theta_t
    if device.type == "cuda":
        torch.cuda.synchronize()

    t_train_0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(epochs):
            err = torch.matmul(X_t, theta_t) - y_t
            grad = torch.matmul(X_t.T, err) / m
            theta_t -= alpha * grad
        if device.type == "cuda":
            torch.cuda.synchronize()
    torch_total_ms = (time.perf_counter() - t_train_0) * 1000.0

    t_d2h_0 = time.perf_counter()
    theta_final = theta_t.cpu().numpy()
    d2h_ms = (time.perf_counter() - t_d2h_0) * 1000.0
    torch_mse, torch_r2 = compute_metrics(X_np, y_np, theta_final)

    print(f"[2] Python - PyTorch ({device.type.upper()})")
    print(f"- Transferencia H2D   : {h2d_ms:.2f} ms")
    print(f"- Entrenamiento Total : {torch_total_ms:.2f} ms ({torch_total_ms / epochs:.4f} ms/época)")
    print(f"- Transferencia D2H   : {d2h_ms:.2f} ms")
    print(f"- MSE Final           : {torch_mse:.6e}")
    print(f"- R² Final            : {torch_r2:.6f}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python benchmark_csv.py ruta/a/tu_dataset.csv [epocas] [alpha]")
        sys.exit(1)
    
    ruta = sys.argv[1]
    ep = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.005
    run_benchmark(ruta, alpha=lr, epochs=ep)