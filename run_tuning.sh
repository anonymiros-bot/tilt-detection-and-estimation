#!/usr/bin/env bash

DATASET_NAME="ff_tune"
TUNING_NAME=`date +"%Y-%m-%d_%H:%M"_posvelacc`

if [ $# -ge 1 ]; then
  DATASET_NAME=$1
fi

if [ $# -ge 2 ]; then
  TUNING_NAME=$2
fi

echo "Running the whole tuning process for dataset name $DATASET_NAME (tuning name: $TUNING_NAME)"

python3.10 ./scripts/tune_estimators.py --estimators MP1-LKF MP1-LKF-BDC MP-LKF MP-LKF-BDC Pose-EKF MEKF-tilt Z-LKF Z-LKF-BDC --dataset "$DATASET_NAME" --log_scale_params --loss_regularization --loss_posvelacc --tuning_name "${TUNING_NAME}"

# tune Z-LKF-BDC and TB-UKF from Z-LKF and TB-EKF results
# python3.10 ./scripts/tune_estimators.py --estimators MP1-LKF-BDC MP-LKF-BDC Z-LKF-BDC --dataset zhao_dataset --log_scale_params True --loss_regularization True --bdc_from_anal True --ukf_from_ekf True --initial_values "runs/tune/$DATASET_NAME/$TUNING_NAME" --tuning_name "${TUNING_NAME}_firstpass"

# finetune all the estimators
# python3.10 ./scripts/tune_estimators.py --estimators MP1-LKF MP1-LKF-BDC MP-LKF MP-LKF-BDC Pose-EKF EKF-tilt Z-LKF Z-LKF-BDC --dataset "$DATASET_NAME" --log_scale_params True --loss_regularization True --initial_values "runs/tune/$DATASET_NAME/$TUNING_NAME" --tuning_name "${TUNING_NAME}_final"
