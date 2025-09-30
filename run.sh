#!/bin/bash

# Loop through a range of integers (e.g., 1 to 5)
for i in {1..1}; do
    # Run the Python script with the loop variable as the argument
    python3 EMILYPreg_UpdatedV2.py --model ltc --id $i --csv_scenario /mnt/data/EMILY/scene2/p1_scen_2_data_1.csv
done

