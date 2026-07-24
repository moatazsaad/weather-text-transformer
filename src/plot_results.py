import os
import pandas as pd
import matplotlib.pyplot as plt

HISTORY_FILE = "outputs/results/training_history.csv"

RESULTS_DIR = "outputs/results"

os.makedirs(RESULTS_DIR, exist_ok=True)

history = pd.read_csv(HISTORY_FILE)

plt.figure(figsize=(8, 5))
plt.plot(history["epoch"], history["loss"], label="Training Loss")
plt.plot(history["epoch"], history["val_loss"], label="Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig(f"{RESULTS_DIR}/loss_plot.png", dpi=300, bbox_inches="tight")
print("Loss plot saved to outputs/results/loss_plot.png")