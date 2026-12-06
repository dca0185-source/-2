import os
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox

# ============================================================
# Monte Carlo + Cholesky + Paired Bootstrap
# Data file must be in the same folder as this Python script.
# Historical returns are simple monthly returns, calculated from prices.
# ============================================================
MU_BASRAH = 0.004937
MU_BRENT = 0.004211
SIGMA_BASRAH = 0.078769
SIGMA_BRENT = 0.071058
RHO = 0.428
HEDGE_RATIO_ORIGINAL = 0.474606
N_SIMULATIONS = 10_000
BOOTSTRAP_REPLICATIONS = 5_000
RANDOM_SEED = 42

DATA_FILE = "البيانات الشهرية لخام برنت والبصرة بعد التعديل(3).xlsx"
DATE_COL = "التاريخ"
BRENT_COL = "السعر المستقبلي لخام برنت"
BASRAH_COL = "السعر الحاضر لخام البصرة"

SCENARIOS = [
    {"name": "الحالة الأصلية", "direction": "original", "rate": 0.00},
    {"name": "زيادة البصرة 2%", "direction": "increase", "rate": 0.02},
    {"name": "زيادة البصرة 4%", "direction": "increase", "rate": 0.04},
    {"name": "زيادة البصرة 6%", "direction": "increase", "rate": 0.06},
    {"name": "انخفاض البصرة 2%", "direction": "decrease", "rate": 0.02},
    {"name": "انخفاض البصرة 4%", "direction": "decrease", "rate": 0.04},
    {"name": "انخفاض البصرة 6%", "direction": "decrease", "rate": 0.06},
]


def choose_data_file():
    """Open a simple file picker so the user does not need to move/copy Excel."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="اختاري ملف بيانات برنت والبصرة Excel",
        initialdir=os.path.join(os.path.expanduser("~"), "OneDrive", "Desktop"),
        filetypes=[("Excel files", "*.xlsx *.xls"), ("All files", "*.*")],
    )
    root.destroy()
    if not path:
        raise FileNotFoundError("لم يتم اختيار ملف البيانات. شغّلي البرنامج واختاري ملف Excel.")
    return path


def load_paired_historical_returns(path):
    df = pd.read_excel(path)
    required = [DATE_COL, BRENT_COL, BASRAH_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"أعمدة غير موجودة في ملف البيانات: {missing}")
    df = df[required].copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df[BRENT_COL] = pd.to_numeric(df[BRENT_COL], errors="coerce")
    df[BASRAH_COL] = pd.to_numeric(df[BASRAH_COL], errors="coerce")
    df = df.dropna().sort_values(DATE_COL).reset_index(drop=True)
    if len(df) < 3:
        raise ValueError("عدد الأسعار الصالحة غير كافٍ لحساب العوائد.")
    # Simple monthly returns: (P_t / P_(t-1)) - 1
    returns = df[[BASRAH_COL, BRENT_COL]].pct_change().dropna()
    returns.columns = ["Basrah", "Brent"]
    if len(returns) < 10:
        raise ValueError("عدد أزواج العوائد التاريخية قليل جداً للاختبار.")
    return returns.to_numpy(dtype=float), returns


def cholesky_correlated_normals(n, rho, rng):
    corr = np.array([[1.0, rho], [rho, 1.0]], dtype=float)
    if not np.allclose(corr, corr.T):
        raise ValueError("مصفوفة الارتباط غير متناظرة.")
    if np.min(np.linalg.eigvalsh(corr)) <= 0:
        raise ValueError("مصفوفة الارتباط ليست موجبة التحديد.")
    L = np.linalg.cholesky(corr)
    z = rng.standard_normal((n, 2))
    return z @ L.T


def run_scenarios():
    rng = np.random.default_rng(RANDOM_SEED)
    z_shared = cholesky_correlated_normals(N_SIMULATIONS, RHO, rng)
    rows = []
    for sc in SCENARIOS:
        rate = sc["rate"]
        direction = sc["direction"]
        factor = 1.0 if direction == "original" else (1.0 + rate if direction == "increase" else 1.0 - rate)
        mu_s = MU_BASRAH * factor
        sigma_s = SIGMA_BASRAH * factor
        mu_f, sigma_f = MU_BRENT, SIGMA_BRENT
        h = HEDGE_RATIO_ORIGINAL if direction == "original" else RHO * sigma_s / sigma_f
        rs = mu_s + sigma_s * z_shared[:, 0]
        rf = mu_f + sigma_f * z_shared[:, 1]
        rh = rs - h * rf
        vb = np.var(rs, ddof=1)
        va = np.var(rh, ddof=1)
        rows.append({
            "الحالة": sc["name"], "معامل التغيير": factor,
            "متوسط البصرة": mu_s, "انحراف البصرة": sigma_s,
            "متوسط برنت": mu_f, "انحراف برنت": sigma_f,
            "الارتباط المستهدف": RHO,
            "الارتباط الفعلي": np.corrcoef(rs, rf)[0, 1],
            "نسبة التحوط": h, "تباين قبل التحوط": vb,
            "تباين بعد التحوط": va,
            "فاعلية التحوط %": (1 - va / vb) * 100,
            "عدد المحاكاة": N_SIMULATIONS, "البذرة": RANDOM_SEED,
        })
    return pd.DataFrame(rows)


def paired_bootstrap(returns):
    """Resample paired (Basrah, Brent) historical monthly returns using shared indices."""
    rng = np.random.default_rng(RANDOM_SEED + 1)
    n = len(returns)
    h_values = np.empty(BOOTSTRAP_REPLICATIONS)
    he_values = np.empty(BOOTSTRAP_REPLICATIONS)
    for b in range(BOOTSTRAP_REPLICATIONS):
        idx = rng.integers(0, n, size=n)  # same indices preserve each month's pair
        sample = returns[idx, :]
        rs, rf = sample[:, 0], sample[:, 1]
        vf = np.var(rf, ddof=1)
        vs = np.var(rs, ddof=1)
        if vf <= 0 or vs <= 0:
            h_values[b] = np.nan
            he_values[b] = np.nan
            continue
        h = np.cov(rs, rf, ddof=1)[0, 1] / vf
        rh = rs - h * rf
        he = 1.0 - np.var(rh, ddof=1) / vs
        h_values[b] = h
        he_values[b] = he

    h_values = h_values[np.isfinite(h_values)]
    he_values = he_values[np.isfinite(he_values)]
    if len(h_values) == 0 or len(he_values) == 0:
        raise RuntimeError("تعذر حساب نتائج Bootstrap؛ تحقق من بيانات العوائد.")

    rs, rf = returns[:, 0], returns[:, 1]
    historical_h = np.cov(rs, rf, ddof=1)[0, 1] / np.var(rf, ddof=1)
    historical_he = 1 - np.var(rs - historical_h * rf, ddof=1) / np.var(rs, ddof=1)
    result = pd.DataFrame([
        {"المؤشر": "عدد أزواج العوائد التاريخية", "التقدير التاريخي": len(returns), "Bootstrap mean": np.nan, "95% CI lower": np.nan, "95% CI upper": np.nan},
        {"المؤشر": "نسبة التحوط المثلى h*", "التقدير التاريخي": historical_h,
         "Bootstrap mean": np.mean(h_values), "95% CI lower": np.percentile(h_values, 2.5), "95% CI upper": np.percentile(h_values, 97.5)},
        {"المؤشر": "فاعلية التحوط HE", "التقدير التاريخي": historical_he,
         "Bootstrap mean": np.mean(he_values), "95% CI lower": np.percentile(he_values, 2.5), "95% CI upper": np.percentile(he_values, 97.5)},
    ])
    distribution = pd.DataFrame({"Bootstrap hedge ratio": h_values, "Bootstrap hedging effectiveness": he_values[:len(h_values)]})
    return result, distribution


def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    data_path = choose_data_file()
    historical_pairs, historical_df = load_paired_historical_returns(data_path)
    scenario_results = run_scenarios()
    bootstrap_summary, bootstrap_distribution = paired_bootstrap(historical_pairs)

    # Results are calculated in Python. CSV files are optional, portable output tables.
    scenario_path = os.path.join(folder, "Monte_Carlo_Seven_Scenarios.csv")
    bootstrap_path = os.path.join(folder, "Bootstrap_Robustness_Results.csv")
    distribution_path = os.path.join(folder, "Bootstrap_Distribution.csv")
    scenario_results.to_csv(scenario_path, index=False, encoding="utf-8-sig")
    bootstrap_summary.to_csv(bootstrap_path, index=False, encoding="utf-8-sig")
    bootstrap_distribution.to_csv(distribution_path, index=False, encoding="utf-8-sig")

    print("\n=== Monte Carlo: الحالات السبع باستخدام Cholesky ===")
    print(scenario_results.to_string(index=False))
    print("\n=== Paired Bootstrap: اختبار المتانة ===")
    print(bootstrap_summary.to_string(index=False))
    print(f"\nملف البيانات المستخدم: {data_path}")
    print(f"عدد أزواج العوائد التاريخية المستخدمة في Bootstrap: {len(historical_pairs)}")
    print(f"عدد تكرارات Bootstrap: {BOOTSTRAP_REPLICATIONS}")
    print("\nحُفظت جداول النتائج بصيغة CSV في مجلد الكود.")
    print(scenario_path)
    print(bootstrap_path)
    print(distribution_path)


if __name__ == "__main__":
    main()
