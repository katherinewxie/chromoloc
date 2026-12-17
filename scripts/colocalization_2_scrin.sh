#!/bin/sh
# Run SCRIN 1.1.0 on an exported section: sh scripts/colocalization_2_scrin.sh work/colocalization/GSM9730462 PROCESSES
set -e
stem=$1
mkdir -p "${stem}_scrin_tmp"
OMP_NUM_THREADS=1 mpirun -n "$2" scrin --detection_method radius --background cooccurrence --mode fast \
  --data_path "$stem.csv" --save_path "${stem}_scrin.csv" --column_name x,y,z,gene,cell --r_check 1 --z_mode continuous \
  --filter_threshold 0.00001 --min_gene_number 5 --min_neighbor_number 1 --expression_level 100 \
  --intermediate_dir "${stem}_scrin_tmp"
rm -r "${stem}_scrin_tmp"
