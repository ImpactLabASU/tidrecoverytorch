# TID Recovery (PyTorch) — EMILYPreg

Physiology-aware **model recovery** and **glucose simulation** for Type-1 Diabetes (including pregnancy scenarios) in PyTorch.  
The entire workflow is executed with **one command** through `run.sh` (no arguments required).

---

## How to run

```bash
./run.sh
```

That’s it. The script runs the full default pipeline: model load/train (if needed), simulation, and evaluation.

---

## What happens inside `run.sh`

- Loads patient-specific training/evaluation data
- Builds the **EMILYPreg** model (PyTorch; LTC/RNN backend)
- Restores a checkpoint if available; otherwise trains using defaults
- Runs the **physiology simulator** (`lossFV2`) at **5-minute resolution**:
  - Downsamples **1-minute inputs → 5-minute bins**  
    • CHO & bolus → sum per 5 min  
    • Basal → mean per 5 min  
    • Glucose → last value of bin  
  - Uses the **first glucose value** as the initial condition
  - Initializes states with:  
    • `Isc1(0) = basal(0)/(kd·Vi)`  
    • `Isc2(0) = kd·Isc1/ka2`  
    • `Ip(0) = ka2·Isc2/ke`  
    • `G(0) = first glucose`
  - Simulates up to **144 steps** (≈12 hours)
- Computes **RMSE** and **MARD** between simulated and ground-truth glucose
- Saves outputs and figures

---

## Data layout

### Per-patient files
Expected under `data/har/UCI HAR Dataset/trainSim/`:

```
P<id>_glucose.txt
P<id>_bolus.txt
P<id>_meal.txt
P<id>_basal.txt
P<id>_Isc1.txt
P<id>_Isc2.txt
P<id>_Ip.txt
P<id>_BW.txt
P<id>_u2ss.txt
```

### Scenario CSVs (1-minute cadence)
Columns (case-insensitive):
- `glucose` (or `bg`, `sensor_glucose`, `cgm`)
- `cho` (or `meal`, `carbs`, `carbohydrates`)
- `bolus` (or `insulin_bolus`, `bolus_units`, `bolus_u`)
- `basal` (or `basal_rate`, `basal_u_per_min`)
- optional: `u2ss`  

`*_label` columns (e.g., `basal_label`, `cho_label`) are ignored.

---

## Outputs

- `results/har/*.csv` — training/evaluation logs  
- `torch_sessions/har/*.pth` — saved checkpoints  
- `sim_vs_truth_5min.csv` — aligned 5-minute ground truth vs simulated glucose  
- `glucose_sim_plot.png` — visualization of ground truth vs simulation  
- `logits.npy` / `mean_logits.pt` — saved learned logits (if enabled in pipeline)

---

## Environment

```bash
conda create -n tidrec python=3.10 -y
conda activate tidrec
pip install torch torchvision torchaudio   # choose CUDA/CPU build as needed
pip install ncps numpy pandas matplotlib
```

---

## Notes

- `lossFV2` performs risk-aware glucose dynamics with insulin/meal delays.  
- MARD excludes very low BG (<10 mg/dL) and applies a small epsilon for stability.  
- Learned parameter logits can be saved and reused without retraining.  

---

## License

Add your license (e.g., MIT) and include a `LICENSE` file.

---

## Maintainers

IMPACT Lab @ Arizona State University
