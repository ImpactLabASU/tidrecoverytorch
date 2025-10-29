#!/usr/bin/env bash
set -euo pipefail

# Base directory containing scenario CSVs
BASE_DIR="/mnt/data/EMILY/scene2"

# Output directory for logs and metrics
OUT_DIR="results/scene2_metrics"
mkdir -p "$OUT_DIR"

# Raw metrics CSV (per run)
RAW_CSV="$OUT_DIR/raw_metrics.csv"
echo "numFile,patient_id,rmse,mard" > "$RAW_CSV"

# Loop across numFile = 1..11 and patient IDs = 1..10
for numFile in $(seq 1 11); do
  for pid in $(seq 1 10); do
    scen_file="${BASE_DIR}/p${pid}_scen_2_data_${numFile}.csv"

    if [[ ! -f "$scen_file" ]]; then
      echo "[WARN] Missing scenario file: $scen_file" | tee -a "$OUT_DIR/missing_files.log"
      continue
    fi

    echo "[INFO] Running patient ${pid}, numFile ${numFile} -> ${scen_file}"

    # Run Python and capture output
    LOG_PATH="$OUT_DIR/log_p${pid}_f${numFile}.txt"
    set +e
    PY_OUT=$(python3 EMILYPreg_UpdatedV2.py --model ltc --id "${pid}" --csv_scenario "${scen_file}" --train 0 2>&1 | tee "$LOG_PATH")
    STATUS=$?
    set -e

    if [[ $STATUS -ne 0 ]]; then
      echo "[ERROR] Python failed for patient ${pid}, numFile ${numFile}. See $LOG_PATH" | tee -a "$OUT_DIR/errors.log"
      continue
    fi

    # Parse metrics from stdout:
    # Expected line: "[CSV Scenario] RMSE: 6.50 mg/dL | MARD: 5.45%"
    rmse=$(printf "%s\n" "$PY_OUT" | awk -F'RMSE: ' '/\[CSV Scenario\] RMSE/ {split($2,a," "); print a[1]; exit}')
    mard=$(printf "%s\n" "$PY_OUT" | awk -F'MARD: ' '/\[CSV Scenario\] RMSE/ {split($2,a,"%"); print a[1]; exit}')

    if [[ -z "${rmse:-}" || -z "${mard:-}" ]]; then
      echo "[WARN] Could not parse metrics for patient ${pid}, numFile ${numFile}. See $LOG_PATH" | tee -a "$OUT_DIR/parse_warnings.log"
      continue
    fi

    echo "${numFile},${pid},${rmse},${mard}" >> "$RAW_CSV"
  done
done

# Summarize: mean and stddev per numFile across patients
SUMMARY_CSV="$OUT_DIR/summary_by_numFile.csv"
awk -F',' '
  BEGIN {
    OFS=",";
    print "numFile,mean_rmse,std_rmse,mean_mard,std_mard,n_patients";
  }
  NR>1 {
    nf=$1; rm=$3+0; md=$4+0;
    n[nf]++; sumR[nf]+=rm; sumsqR[nf]+=rm*rm; sumM[nf]+=md; sumsqM[nf]+=md*md;
  }
  END {
    for (i=1; i<=11; i++) {
      if (n[i]>0) {
        meanR=sumR[i]/n[i];
        varR=sumsqR[i]/n[i]-meanR*meanR; if (varR<0) varR=0;
        stdR=sqrt(varR);

        meanM=sumM[i]/n[i];
        varM=sumsqM[i]/n[i]-meanM*meanM; if (varM<0) varM=0;
        stdM=sqrt(varM);

        printf "%d,%.6f,%.6f,%.6f,%.6f,%d\n", i, meanR, stdR, meanM, stdM, n[i];
      } else {
        printf "%d,NA,NA,NA,NA,0\n", i;
      }
    }
  }
' "$RAW_CSV" > "$SUMMARY_CSV"

echo "[DONE] Raw metrics:    $RAW_CSV"
echo "[DONE] Summary metrics: $SUMMARY_CSV"

