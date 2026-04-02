# Tilt Detection and Estimation

Framework for benchmarking and tuning state estimators for vision-based UAV tracking with observed position and tilt (thrust direction). Implements multiple Kalman filter variants, tunes parameters using CMA-ES, and evaluates on recorded flight datasets.

Accompanies the paper *"Towards Agile Vision-Based Multi-UAV Flight: Revisiting State Estimation"* (submitted to IROS 2026).

## Implemented Estimators

Estimators are divided into **position-only** (using only position measurements) and **pose-aware** (using position + tilt/orientation).

**BDC** = Block-Diagonal Covariance of process noise.

### Position-only

| Estimator | Description | Paper name |
|-----------|-------------|------------|
| MP1-LKF | LKF, 1st order mass point model (constant velocity), position measurements | CV-KF |
| MP1-LKF-BDC | MP1-LKF with block-diagonal process noise covariance | CV-KF+BDC |
| MP-LKF | LKF, 2nd order mass point model (constant acceleration), position measurements | CA-KF |
| MP-LKF-BDC | MP-LKF with block-diagonal process noise covariance | CA-KF+BDC |
| MP-MHE | Moving-horizon estimator, 3rd order mass point model, position measurements | *experimental, requires Acados* |

### Pose-aware

| Estimator | Description | Paper name |
|-----------|-------------|------------|
| Z-LKF | LKF, 2nd order mass point model, position + z-axis (thrust direction) measurements | Z-KF |
| Z-LKF-BDC | Z-LKF with block-diagonal process noise covariance | Z-KF+BDC |
| Pose-EKF | EKF, 1st order dynamics, orientation injected into process model | Pose-KF |
| MEKF-tilt | Multiplicative EKF, 1st order dynamics, position + orientation measurements | MEKF |
| MEKF-tilt-BDC | MEKF-tilt with block-diagonal process noise covariance | MEKF+BDC |
| TB-EKF | EKF with Tait-Bryan orientation representation | *experimental* |
| TB-UKF | UKF variant of TB-EKF | *experimental* |
| SE3-MHE | Moving-horizon estimator on SE(3), position + orientation measurements | *experimental, requires Acados* |

## Repository Structure

```
scripts/
  estimators/           Estimator implementations
  impl/                 Utilities (data loading, evaluation, plotting)
  tune_estimators.py    Parameter tuning (CMA-ES)
  evaluate_estimators.py  Evaluation on held-out data
  dataset_analysis.py   Dataset inspection
cluster/                HPC cluster support (Apptainer, batch jobs)
```

## Installation

### Native

1. Create and activate a conda environment:
```bash
conda create -n tilttuneenv python=3.12.3
conda activate tilttuneenv
```

2. Install Python dependencies:
```bash
pip install numpy scipy matplotlib PyYAML cma joblib linear_operator
```

### Optional: Acados (for MHE estimators only)
MP-MHE and SE3-MHE require [Acados](https://docs.acados.org/installation/index.html#linux-mac) and its [Python interface](https://docs.acados.org/python_interface/index.html). All other estimators work without it.
```bash
pip install -e <acados_root>/interfaces/acados_template
```

## Data

Download benchmark datasets and pre-tuned parameters:
```bash
./setup_data.sh
```

This downloads `data/` (flight recordings) and `runs/` (tuned estimator parameters) from Google Drive. Requires `gdown` (auto-installed if missing).

## Usage

### Tuning

Tune estimator parameters using CMA-ES:
```bash
./run_tuning.sh [dataset_name] [tuning_name]
```
Example: `./run_tuning.sh unreal_train` (see `data/` for available datasets). Results saved to `runs/tune/`.

### Evaluation

Evaluate tuned estimators on held-out data:
```bash
./run_evaluation.sh [tune_dataset_name] [eval_dataset_name]
```
Example: `./run_evaluation.sh unreal_train unreal_test` (reproduces Table II from the paper).

### HPC Cluster (optional)

For running on HPC clusters, we provide [Apptainer](https://apptainer.org/) (formerly Singularity) container support.

Build the container image:
```bash
cd cluster/singularity
apptainer build tilttune_image.sif tilttune_image.def
mv tilttune_image.sif ../../
```

Batch jobs (assumes repo in `$HOME/tilt-detection-and-estimation`):
```bash
sbatch cluster/batch_jobs/tune/tune_job.sh
sbatch cluster/batch_jobs/eval/eval_job.sh
```

Interactive:
```bash
srun -p cpufast --cpus-per-task=64 --mem-per-cpu=4GB --mpi=none --pty bash -i
apptainer run --nv tilttune_image.sif bash
```

## Citation

```bibtex
@article{TODO,
  title={Towards Agile Vision-Based Multi-UAV Flight: Revisiting State Estimation},
  author={...},
  journal={submitted to IROS 2026},
  year={2026}
}
```