import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def parse_fasta_lengths(fasta_path: Path) -> list:
    lengths = []
    current_len = 0
    with open(fasta_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_len > 0:
                    lengths.append(current_len)
                    current_len = 0
            else:
                current_len += len(line)
        if current_len > 0:
            lengths.append(current_len)
    return lengths

def calculate_cohens_d(group1, group2):
    """Calculates Cohen's d for effect size of length difference."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # Pooled standard deviation
    pooled_sd = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_sd == 0:
        return 0.0
        
    d = (np.mean(group1) - np.mean(group2)) / pooled_sd
    return abs(d)

def load_and_analyze_datasets(data_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    stats_rows = []
    
    for item in data_root.iterdir():
        if item.is_dir():
            fasta_file = item / "seqs.fasta"
            class_file = item / "classes.txt"
            
            if fasta_file.exists() and class_file.exists():
                dataset_name = item.name
                domain = "HIV" if "hiv" in dataset_name.lower() else "Non-HIV"
                
                lengths = parse_fasta_lengths(fasta_file)
                
                with open(class_file, 'r') as f:
                    classes = [line.strip().lower() for line in f if line.strip()]
                
                if len(lengths) != len(classes):
                    print(f"[WARN] Mismatch in {dataset_name}. Skipping.")
                    continue
                
                pos_lengths = []
                neg_lengths = []
                    
                for seq_len, cls in zip(lengths, classes):
                    is_pos = cls in ['1', 'true', 'positive', 'pos']
                    label = "Positive (AMP)" if is_pos else "Negative (Background)"
                    
                    if is_pos:
                        pos_lengths.append(seq_len)
                    else:
                        neg_lengths.append(seq_len)
                        
                    rows.append({
                        "Dataset": dataset_name,
                        "Domain": domain,
                        "Length": seq_len,
                        "Class": label
                    })
                
                # Calculate the mathematical bias
                if pos_lengths and neg_lengths:
                    d_score = calculate_cohens_d(pos_lengths, neg_lengths)
                    stats_rows.append({
                        "Dataset": dataset_name,
                        "Domain": domain,
                        "Cohen's d": round(d_score, 3),
                        "Bias Level": "Severe" if d_score > 0.8 else "Moderate" if d_score > 0.5 else "Low"
                    })
                    
    return pd.DataFrame(rows), pd.DataFrame(stats_rows)

def plot_individual_histograms(df: pd.DataFrame, out_dir: Path):
    """
    Generates an overlapping bin plot for each dataset.
    Dynamically disables KDE if the dataset lacks length variance.
    """
    hist_dir = out_dir / "dataset_histograms"
    hist_dir.mkdir(parents=True, exist_ok=True)
    
    datasets = df['Dataset'].unique()
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    palette = {"Positive (AMP)": "#d62728", "Negative (Background)": "#1f77b4"}
    
    for dataset in datasets:
        df_sub = df[df['Dataset'] == dataset]
        
        # --- THE FIX: Check if KDE will mathematically explode ---
        # If any class has only 1 unique length, variance is 0. 
        safe_to_kde = True
        for cls in df_sub['Class'].unique():
            if df_sub[df_sub['Class'] == cls]['Length'].nunique() <= 1:
                safe_to_kde = False
                break
                
        fig, ax = plt.subplots(figsize=(8, 5))
        
        sns.histplot(
            data=df_sub,
            x="Length",
            hue="Class",
            palette=palette,
            bins=40,
            kde=safe_to_kde,  # Dynamically falls back to False if variance is 0
            element="bars",
            alpha=0.5,
            ax=ax
        )
        
        # Safely cut off outliers (only if there's actual spread)
        if safe_to_kde:
            p98 = df_sub['Length'].quantile(0.98)
            ax.set_xlim(0, max(p98, 10)) # Give it at least 10 AAs of breathing room
            
        ax.set_title(f"Length Distribution Histogram: {dataset}", 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel("Sequence Length (Amino Acids)", fontweight='bold')
        ax.set_ylabel("Sequence Count", fontweight='bold')
        
        sns.despine()
        plt.tight_layout()
        
        out_png = hist_dir / f"histogram_{dataset}.png"
        fig.savefig(out_png, dpi=300)
        plt.close(fig)
        
    print(f"[ok] Generated {len(datasets)} dataset histograms in {hist_dir.name}/")

def plot_domain_length_bias(df: pd.DataFrame, stats_df: pd.DataFrame, domain: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df_domain = df[df['Domain'] == domain].copy()
    if df_domain.empty:
        return
        
    # Sort datasets by their Cohen's d score (Most biased at the top)
    stats_domain = stats_df[stats_df['Domain'] == domain].sort_values(by="Cohen's d", ascending=False)
    datasets_sorted = stats_domain['Dataset'].tolist()
    
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    fig, ax = plt.subplots(figsize=(10, max(6, len(datasets_sorted) * 0.5)))
    
    palette = {"Positive (AMP)": "#d62728", "Negative (Background)": "#1f77b4"}
    
    sns.boxplot(
        data=df_domain,
        y="Dataset",
        x="Length",
        hue="Class",
        order=datasets_sorted,
        palette=palette,
        orient="h",
        fliersize=3,
        linewidth=1.2,
        ax=ax
    )
    
    ax.set_title(f"Sequence Length Bias: {domain} Datasets\n(Sorted by Cohen's d Effect Size)", 
                 fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel("Sequence Length (Amino Acids)", fontsize=14, fontweight='bold')
    ax.set_ylabel("Dataset", fontsize=14, fontweight='bold')
    
    # Cut off insane outliers for readability
    p98 = df_domain['Length'].quantile(0.98)
    ax.set_xlim(0, p98)
    
    plt.legend(title="Sequence Class", bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)
    sns.despine(left=True)
    plt.tight_layout()
    
    out_png = out_dir / f"length_bias_boxplot_{domain}.png"
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[ok] Wrote {domain} plot -> {out_png.name}")

if __name__ == "__main__":
    DATA_ROOT = Path("./data/peptidereactor") # UPDATE THIS
    OUT_DIR = Path("./outputs/peptidereactor/analysis/length")
    
    print("Parsing sequences and calculating bias metrics...")
    df_lengths, df_stats = load_and_analyze_datasets(DATA_ROOT)
    
    if not df_lengths.empty:
        # Save the hard numbers
        
        stats_csv = OUT_DIR / "length_bias_cohens_d.csv"
        stats_csv.parent.mkdir(parents=True, exist_ok=True)
        df_stats.to_csv(stats_csv, index=False)
        print(f"[ok] Bias metrics saved to {stats_csv}")
        
        # Plot the separated domains
        plot_domain_length_bias(df_lengths, df_stats, "HIV", OUT_DIR)
        plot_domain_length_bias(df_lengths, df_stats, "Non-HIV", OUT_DIR)
        plot_individual_histograms(df_lengths, OUT_DIR)
    else:
        print("No data found. Check your DATA_ROOT path!")