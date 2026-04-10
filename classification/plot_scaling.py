import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns # Optional, but makes the style look nicer

# --- Configuration ---
CSV_FILE = 'sharks_training_progression.csv'

# Map your class indices to actual names here
class_names = {
    0: "Blacktip", 
    1: "Grey Reef", 
    2: "Nurse", 
    3: "Whitetip"
}

# --- Load Data ---
try:
    df = pd.read_csv(CSV_FILE)
except FileNotFoundError:
    print(f"Error: Could not find {CSV_FILE}. Make sure you ran the training script first.")
    exit()

# --- Plotting ---
plt.figure(figsize=(8, 6))
sns.set_style("whitegrid") # Sets a clean background grid

# 1. Plot individual classes
# We loop through the keys in your class_names dictionary
colors = ["seagreen", "skyblue", "royalblue", "navy"]
for class_idx, class_label in class_names.items():
    col_name = f'class_{class_idx}_acc'
    
    # Check if the column exists in the CSV before plotting
    if col_name in df.columns:
        plt.plot(
            df['samples_per_class_requested'], 
            df[col_name], 
            marker='o',       # This adds the dots
            linestyle='-',    # Solid line
            linewidth=2,
            label=class_label,
            color=f"{colors[class_idx]}"
        )

# 2. (Optional) Plot Overall Accuracy as a dashed black line for comparison
if 'overall_acc' in df.columns:
    plt.plot(
        df['samples_per_class_requested'], 
        df['overall_acc'], 
        marker='',        # No dots for the average, to keep it clean
        linestyle='--',   # Dashed line
        color='black', 
        linewidth=2, 
        alpha=0.7, 
        label='Species mean'
    )

# --- Formatting ---
# plt.title('Validation Accuracy vs. Training Data Size', fontsize=16)
plt.xlabel('# training samples (per class)', fontsize=12)
plt.ylabel('Validation accuracy (%)', fontsize=12)

# Set the x-axis ticks to match your data points exactly (optional)
# plt.xticks(df['samples_per_class_requested'])
plt.axvline(1750, ls="--", color="firebrick", label="Class imbalance starts")

plt.legend(fontsize=10, fancybox=True)
plt.ylim(0, 105) # Lock y-axis from 0 to 100%
plt.xticks(df["samples_per_class_requested"])
# plt.xlim(200, 1800)

plt.tight_layout()
plt.savefig("plots/scaling_relationships.png", dpi=200)
plt.show()