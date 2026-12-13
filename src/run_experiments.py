import os
import time
import platform
import tracemalloc
import warnings
import logging

import numpy as np
import pandas as pd
import psutil
import sklearn
import codecarbon
from codecarbon import EmissionsTracker

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
logging.getLogger("codecarbon").setLevel(logging.ERROR)

os.makedirs("results/figures", exist_ok=True)

SEEDS = [42, 100, 2024, 7, 99]
FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]


def save_system_info():
    ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    info = (
        f"OS: {platform.system()} {platform.release()} ({platform.version()})\n"
        f"Processor: {platform.processor()}\n"
        f"Physical Cores: {psutil.cpu_count(logical=False)}, Logical Cores: {psutil.cpu_count(logical=True)}\n"
        f"Total RAM: {ram_gb} GB\n"
        f"Python: {platform.python_version()}\n"
        f"scikit-learn: {sklearn.__version__}\n"
        f"pandas: {pd.__version__}\n"
        f"numpy: {np.__version__}\n"
        f"codecarbon: {codecarbon.__version__}\n"
        f"psutil: {psutil.__version__}\n"
    )
    with open("results/system_info.txt", "w", encoding="utf-8") as f:
        f.write(info)
    print("=== Sistem Bilgileri Kaydedildi ===")
    print(info)


def load_data():
    print("Veri seti OpenML'den indiriliyor (Students Dropout & Academic Success - ID: 46960)...")
    data = fetch_openml(data_id=46960, as_frame=True, parser="auto")
    X = data.data
    le = LabelEncoder()
    y = le.fit_transform(data.target.astype(str))

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    print(f"Veri yüklendi: {X.shape[0]} öğrenci, {X.shape[1]} özellik, {len(le.classes_)} sınıf ({list(le.classes_)}).\n")
    return X, y, preprocessor


def measure_phase(func):
    """Süre (sn), Peak RAM (MB) ve Enerji (Joule, Wh) tüketimini ölçer."""
    tracker = EmissionsTracker(save_to_file=False, measure_power_secs=1, log_level="error")
    tracemalloc.start()
    tracker.start()
    t0 = time.perf_counter()

    result = func()

    elapsed = time.perf_counter() - t0
    tracker.stop()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    energy_kwh = 0.0
    if getattr(tracker, "final_emissions_data", None) is not None:
        energy_kwh = tracker.final_emissions_data.energy_consumed or 0.0

    energy_wh = energy_kwh * 1000.0
    energy_joules = energy_kwh * 3_600_000.0
    peak_ram_mb = peak_bytes / (1024 ** 2)

    return result, elapsed, peak_ram_mb, energy_joules, energy_wh


def get_models(seed):
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=1),
        "SVM (RBF)": SVC(kernel="rbf", random_state=seed),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
    }


def main():
    save_system_info()
    X, y, preprocessor = load_data()

    results = []
    total_runs = len(SEEDS) * len(FRACTIONS) * 5
    current_run = 0

    for seed in SEEDS:
        X_train_full, X_test_raw, y_train_full, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y
        )
        X_train_full_proc = preprocessor.fit_transform(X_train_full)
        X_test_proc = preprocessor.transform(X_test_raw)

        for frac in FRACTIONS:
            if frac < 1.0:
                X_train_sub, _, y_train_sub, _ = train_test_split(
                    X_train_full_proc, y_train_full, train_size=frac, random_state=seed, stratify=y_train_full
                )
            else:
                X_train_sub, y_train_sub = X_train_full_proc, y_train_full

            models = get_models(seed)
            for model_name, model in models.items():
                current_run += 1
                print(
                    f"[{current_run}/{total_runs}] Seed={seed} | Veri=%{int(frac*100)} "
                    f"({len(y_train_sub)} kayıt) | Model={model_name}..."
                )

                _, train_time, train_ram, train_j, train_wh = measure_phase(
                    lambda: model.fit(X_train_sub, y_train_sub)
                )

                y_pred, infer_time, infer_ram, infer_j, infer_wh = measure_phase(
                    lambda: model.predict(X_test_proc)
                )

                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
                rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
                f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

                results.append({
                    "seed": seed,
                    "data_fraction": frac,
                    "train_samples": len(y_train_sub),
                    "test_samples": len(y_test),
                    "model": model_name,
                    "train_time_s": round(train_time, 6),
                    "infer_time_s": round(infer_time, 6),
                    "train_peak_ram_mb": round(train_ram, 4),
                    "infer_peak_ram_mb": round(infer_ram, 4),
                    "train_energy_j": round(train_j, 6),
                    "infer_energy_j": round(infer_j, 6),
                    "train_energy_wh": round(train_wh, 8),
                    "infer_energy_wh": round(infer_wh, 8),
                    "accuracy": round(acc, 4),
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1_score": round(f1, 4),
                })

                pd.DataFrame(results).to_csv("results/metrics.csv", index=False)

    print("\nTÜM DENEYLER TAMAMLANDI! Sonuçlar: results/metrics.csv")


if __name__ == "__main__":
    main()