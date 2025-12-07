#!/bin/bash

# Array of D_dim values
D_DIMS=(2 8 32 512)

# Array of pred_type values
PRED_TYPES=("x" "v" "e")

# Loop through all combinations
for D_DIM in "${D_DIMS[@]}"; do
    for PRED_TYPE in "${PRED_TYPES[@]}"; do
        echo "================================"
        echo "Running experiment: D_dim=${D_DIM}, pred_type=${PRED_TYPE}"
        echo "================================"
        
        python train_2d.py \
            --D_dim ${D_DIM} \
            --pred_type ${PRED_TYPE} \
            --loss_type v \
        
        echo ""
        echo "Completed: D_dim=${D_DIM}, pred_type=${PRED_TYPE}"
        echo ""
    done
done

echo "All experiments completed!"
