# GolfProj.py
# ------------------------------------------------------------
# Purpose: Load two PGA stat CSVs (e.g., GIR% and Scoring),
# clean/standardize columns, merge reliably (by PLAYER_ID if
# present, else by Player name), write a cleaned merged CSV, and
# generate clear matplotlib visualizations saved to disk.
# Also runs a linear regression (Scoring_Avg ~ GIR_Pct) using
# scikit-learn and produces a regression plot.
# ------------------------------------------------------------

import pandas as pd
import unicodedata
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.linear_model import LinearRegression  # <-- added

# ========= 1) CONFIG: point directly to Downloads =========
FILE1_PATH = Path(r"C:\Users\hugga\Downloads\stats (1).csv")  # GIR% export
FILE2_PATH = Path(r"C:\Users\hugga\Downloads\stats.csv")      # Scoring Average export
OUTPUT_PATH = Path(r"C:\Users\hugga\Downloads\pga_merged_cleaned.csv")
FIG_DIR = Path(r"C:\Users\hugga\Downloads\pga_figures")

# ========= 2) HELPERS =========
def normalize_whitespace(s: str) -> str:
    if pd.isna(s):
        return s
    # Unicode normalize (handles accents consistently), strip, collapse spaces
    s = unicodedata.normalize("NFKC", str(s))
    s = s.strip()
    s = " ".join(s.split())
    return s

def to_float(val):
    """
    Convert strings like '72.15%', '6,471', ' 70.682 ' to float safely.
    Non-convertible values -> NaN.
    """
    if pd.isna(val):
        return pd.NA
    s = str(val)
    s = s.replace(",", "")  # remove thousands separators
    s = s.replace("%", "")  # strip percent signs
    s = s.strip()
    try:
        return float(s)
    except Exception:
        return pd.NA

def read_csv_safe(path: Path) -> pd.DataFrame:
    # Try utf-8; if needed, you could add fallback encodings here.
    return pd.read_csv(path, encoding="utf-8", engine="python")

def ensure_fig_dir():
    os.makedirs(FIG_DIR, exist_ok=True)

def savefig(fname: str, dpi=200, bbox_inches="tight"):
    ensure_fig_dir()
    out = FIG_DIR / fname
    plt.savefig(out, dpi=dpi, bbox_inches=bbox_inches)
    print(f"Saved figure -> {out}")

# ========= 3) READ FILES =========
print(f"Reading:\n - {FILE1_PATH}\n - {FILE2_PATH}")
df1 = read_csv_safe(FILE1_PATH)
df2 = read_csv_safe(FILE2_PATH)

print("\nColumns in file 1:", list(df1.columns))
print("Columns in file 2:", list(df2.columns))

# ========= 4) STANDARDIZE COLUMN NAMES =========
# File 1 (likely GIR% export)
rename_map_1 = {
    "PLAYER": "Player",
    "PLAYER_ID": "Player_ID",
    "%": "GIR_Pct",
    "GREENS HIT": "Greens_Hit",
    "# HOLES": "Holes",
    "RELATIVE/PAR": "Relative_to_Par",
}
df1 = df1.rename(columns={k: v for k, v in rename_map_1.items() if k in df1.columns})

# File 2 (likely Scoring Average export)
rename_map_2 = {
    "PLAYER": "Player",
    "PLAYER_ID": "Player_ID",
    "AVG": "Scoring_Avg",
    "TOTAL STROKES": "Total_Strokes",
    "TOTAL ADJUSTMENT": "Total_Adjustment",
    "TOTAL ROUNDS": "Total_Rounds",
}
df2 = df2.rename(columns={k: v for k, v in rename_map_2.items() if k in df2.columns})

# ========= 5) KEEP ONLY USEFUL COLUMNS & CLEAN TYPES =========
keep1 = [c for c in ["Player_ID", "Player", "GIR_Pct", "Greens_Hit", "Holes", "Relative_to_Par"] if c in df1.columns]
keep2 = [c for c in ["Player_ID", "Player", "Scoring_Avg", "Total_Strokes", "Total_Adjustment", "Total_Rounds"] if c in df2.columns]
df1 = df1[keep1].copy()
df2 = df2[keep2].copy()

# Standardize Player names
if "Player" in df1.columns:
    df1["Player"] = df1["Player"].map(normalize_whitespace)
if "Player" in df2.columns:
    df2["Player"] = df2["Player"].map(normalize_whitespace)

# Convert numerics
for col in ["GIR_Pct", "Relative_to_Par"]:
    if col in df1.columns:
        df1[col] = df1[col].map(to_float)

for col in ["Greens_Hit", "Holes"]:
    if col in df1.columns:
        df1[col] = pd.to_numeric(df1[col], errors="coerce")

for col in ["Scoring_Avg", "Total_Strokes", "Total_Adjustment", "Total_Rounds"]:
    if col in df2.columns:
        df2[col] = df2[col].map(to_float)

# Deduplicate just in case (prefer Player_ID when present)
subset1 = ["Player_ID"] if "Player_ID" in df1.columns else ["Player"]
subset2 = ["Player_ID"] if "Player_ID" in df2.columns else ["Player"]
df1 = df1.drop_duplicates(subset=subset1)
df2 = df2.drop_duplicates(subset=subset2)

# ========= 6) MERGE (prefer Player_ID; fallback to Player) =========
merged = None
merge_key = None

if "Player_ID" in df1.columns and "Player_ID" in df2.columns:
    merge_key = "Player_ID"
    merged = pd.merge(df1, df2, on="Player_ID", how="inner")
    # If we have two Player columns (from both sides), coalesce them
    if "Player_x" in merged.columns and "Player_y" in merged.columns:
        merged["Player"] = merged["Player_x"].fillna(merged["Player_y"])
        merged = merged.drop(columns=["Player_x", "Player_y"])
elif "Player" in df1.columns and "Player" in df2.columns:
    merge_key = "Player"
    merged = pd.merge(df1, df2, on="Player", how="inner")
else:
    raise ValueError("Neither Player_ID nor Player present in both files to merge on.")

# Arrange columns nicely
preferred_order = [
    "Player_ID", "Player", "GIR_Pct", "Greens_Hit", "Holes", "Relative_to_Par",
    "Scoring_Avg", "Total_Strokes", "Total_Adjustment", "Total_Rounds"
]
cols = [c for c in preferred_order if c in merged.columns] + [c for c in merged.columns if c not in preferred_order]
merged = merged[cols]

# ========= 7) SAVE & PRINT SUMMARY =========
merged.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
print(f"\nMerged on: {merge_key}")
print(f"Saved cleaned file to: {OUTPUT_PATH.resolve()}")
print("\nMerged shape:", merged.shape)
print("\nNull counts:\n", merged.isna().sum())
print("\nSample rows:\n", merged.head(10).to_string(index=False))

# ========= 8) VISUALIZATIONS (matplotlib only) =========
# Ensure GIR_Pct and Scoring_Avg are available
num_df = merged.copy()
if "GIR_Pct" in num_df.columns:
    num_df["GIR_Pct"] = pd.to_numeric(num_df["GIR_Pct"], errors="coerce")
if "Scoring_Avg" in num_df.columns:
    num_df["Scoring_Avg"] = pd.to_numeric(num_df["Scoring_Avg"], errors="coerce")

# Drop rows missing key numeric fields for plots
plot_df = num_df.dropna(subset=[c for c in ["GIR_Pct", "Scoring_Avg"] if c in num_df.columns]).copy()

# 8.1 Top-15 GIR% bar chart
if "GIR_Pct" in plot_df.columns:
    top15 = plot_df.sort_values("GIR_Pct", ascending=False).head(15)
    plt.figure(figsize=(10, 6))
    plt.barh(top15["Player"], top15["GIR_Pct"])
    plt.gca().invert_yaxis()
    plt.xlabel("GIR %")
    plt.title("Top 15 Players by GIR%")
    for i, v in enumerate(top15["GIR_Pct"]):
        plt.text(v, i, f" {v:.1f}", va="center")
    savefig("01_top15_gir_pct.png")
    plt.close()

# 8.2 Scatter: GIR% vs Scoring Average + best-fit line + correlation
if all(c in plot_df.columns for c in ["GIR_Pct", "Scoring_Avg"]):
    x = plot_df["GIR_Pct"].astype(float)
    y = plot_df["Scoring_Avg"].astype(float)

    # Correlation (Pearson)
    corr = np.corrcoef(x, y)[0, 1]
    m, b = np.polyfit(x, y, 1)  # linear fit

    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, alpha=0.6)
    # best-fit line
    xs = np.linspace(x.min(), x.max(), 200)
    plt.plot(xs, m*xs + b, linewidth=2)

    plt.xlabel("GIR %")
    plt.ylabel("Scoring Average (lower is better)")
    plt.title(f"GIR% vs Scoring Average (r = {corr:.2f})")
    savefig("02_scatter_gir_vs_scoring.png")
    plt.close()
    print(f"Pearson correlation GIR% vs Scoring Avg: {corr:.3f}")

# 8.3 Correlation heatmap (matplotlib-only)
numeric_cols = [c for c in ["GIR_Pct", "Greens_Hit", "Holes", "Relative_to_Par",
                            "Scoring_Avg", "Total_Strokes", "Total_Adjustment", "Total_Rounds"]
                if c in num_df.columns]
if numeric_cols:
    corr_mat = num_df[numeric_cols].apply(pd.to_numeric, errors="coerce").corr()

    plt.figure(figsize=(8, 6))
    im = plt.imshow(corr_mat, interpolation="nearest")
    plt.xticks(range(len(numeric_cols)), numeric_cols, rotation=45, ha="right")
    plt.yticks(range(len(numeric_cols)), numeric_cols)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title("Correlation Heatmap")
    # Annotate cells
    for i in range(corr_mat.shape[0]):
        for j in range(corr_mat.shape[1]):
            plt.text(j, i, f"{corr_mat.iloc[i, j]:.2f}",
                     ha="center", va="center", color="black", fontsize=8)
    plt.tight_layout()
    savefig("03_correlation_heatmap.png")
    plt.close()

# 8.4 Histograms for key metrics
hist_cols = [c for c in ["GIR_Pct", "Scoring_Avg"] if c in plot_df.columns]
for col in hist_cols:
    data = pd.to_numeric(plot_df[col], errors="coerce").dropna()
    if data.empty:
        continue
    plt.figure(figsize=(8, 5))
    plt.hist(data, bins=20)
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.title(f"Distribution of {col}")
    savefig(f"04_hist_{col}.png")
    plt.close()

# ========= 8.5 Linear Regression (scikit-learn) + Regression Plot =========
if all(c in plot_df.columns for c in ["GIR_Pct", "Scoring_Avg"]):
    reg_df = plot_df.dropna(subset=["GIR_Pct", "Scoring_Avg"]).copy()
    X = reg_df[["GIR_Pct"]].astype(float).values  # shape (n,1)
    y = reg_df["Scoring_Avg"].astype(float).values

    # Fit linear regression
    lr = LinearRegression()
    lr.fit(X, y)

    r2 = lr.score(X, y)
    coef = lr.coef_[0]
    intercept = lr.intercept_
    print("\nLinear Regression: Scoring_Avg ~ GIR_Pct")
    print(f"Equation: Scoring_Avg = {coef:.3f} * GIR_Pct + {intercept:.3f}")
    print(f"R² = {r2:.3f}")

    # Regression plot
    x_grid = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
    y_pred_line = lr.predict(x_grid)

    plt.figure(figsize=(8, 6))
    # Scatter of actual points
    plt.scatter(X, y, alpha=0.6)
    # Fitted line
    plt.plot(x_grid.flatten(), y_pred_line, linewidth=2)

    # Annotate with equation and R^2
    eq_text = f"y = {coef:.3f}x + {intercept:.3f}\n$R^2$ = {r2:.3f}"
    # Place the text in the top-right-ish corner of the plot area
    x_text = float(np.percentile(X, 80))
    y_text = float(np.percentile(y, 20))  
    plt.text(x_text, y_text, eq_text, fontsize=10, ha="left", va="top")

    plt.xlabel("GIR %")
    plt.ylabel("Scoring Average (lower is better)")
    plt.title("Linear Regression: Scoring Average ~ GIR%")
    savefig("05_regression_gir_vs_scoring.png")
    plt.close()

print("\nAll figures saved to:", FIG_DIR.resolve())
