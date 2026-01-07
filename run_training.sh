#!/bin/bash

# Create logs directory
mkdir -p logs

# Get timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="logs/training_${TIMESTAMP}.log"

echo "Starting JEPA training..."
echo "Log file: $LOG_FILE"
echo "Monitor with: tail -f $LOG_FILE"

# Run training with logging
nohup python trainer.py \
    --config configs/jepa_config.yaml \
    2>&1 | tee "$LOG_FILE" &

PID=$!
echo "Training PID: $PID"
echo "Save this PID to stop later: kill $PID"