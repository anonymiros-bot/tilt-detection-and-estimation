#!/usr/bin/env bash

TUNE_DATASET_NAME="ff_tune"
EVAL_DATASET_NAME="ff_eval"

if [ $# -ge 1 ]; then
  TUNE_DATASET_NAME=$1
fi

if [ $# -ge 2 ]; then
  EVAL_DATASET_NAME=$2
fi

echo "Running the whole evaluation process on dataset name $EVAL_DATASET_NAME (tune dataset name: $TUNE_DATASET_NAME)"

python3.10 ./scripts/evaluate_estimators.py --estimators MP1-LKF MP1-LKF-BDC MP-LKF MP-LKF-BDC Pose-EKF MEKF-tilt Z-LKF Z-LKF-BDC --tune_dataset $TUNE_DATASET_NAME --eval_dataset $EVAL_DATASET_NAME
