#!/usr/bin/env python3
import okf
from okf import OKF

'''
The KF model (OKF object) can be adjusted to any new filtering problem via its arguments.
This module provides an example for such arguments, corresponding to a simplified 2D lidar problem.

Note:
    - model_args() returns the arguments for the constructor OKF().
    - F is of size (dim_x, dim_x) = (4, 4).
    - H is of size (dim_z, dim_x) = (2, 4).
    - Trajectory initialization:
        Either init_z2x or x0 need to be defined.
        If x0 is defined, then every trajectory is initialized to the initial guess x=x0.
        Otherwise, the state is initialized to x=init_z2x(z) - only after an observation is received.
        In this example, we prefer the latter: we derive the initialization from the first observation.

Specifically, for the simplified 2D lidar problem:
    - The system state is its location and velocity (x,y,vx,vy).
    - The dynamics model is a constant-velocity motion.
    - The observation model is a single sensor with known location that observes the location (x,y).
    - The goal is to predict either the state (x,y,vx,vy) or the location (x,y).

Written by Ido Greenberg, 2021
'''

import numpy as np
import torch
from estimators.mplkf import MPLKF
import copy

import os
from pathlib import Path
import argparse
import datetime
# Related third party imports
import numpy as np
import yaml
from stable_baselines3.common.vec_env import VecMonitor
import pandas as pd
import pickle as pkl

# Local application/library specific imports

from impl.utils import *
from impl.data_loader import load_datasets
from impl.estimation_evaluator import EstimationEvaluator

dt = 0.04

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
                        prog="test_okf",
                        description="This program tunes the Optimized Kalman Filter using the selected data.",
                        epilog="Good luck!")

    parser.add_argument("--config_path", type=str, help="path to the YAML config file", default="config/config.yaml")
    parser.add_argument("--data_path", type=str, help="path of the \"data\" folder", default="data")
    parser.add_argument("--runs_path", type=str, help="path of the \"runs\" folder", default="runs")
    parser.add_argument("--dataset", type=str, help="name of the dataset within the \"../data\" folder to be used for the tuning", required=True)
    parser.add_argument("--tune_dataset", help="name of the dataset within the \"data\" folder that was used for the tuning", type=str, required=True)

    args = parser.parse_args()

    config_file_path = args.config_path
    data_path = args.data_path
    runs_path = args.runs_path
    dataset_name = args.dataset
    tune_dataset_name = args.tune_dataset

    with open(config_file_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    ## | -------------------- load the dataset -------------------- |
    sim_states, observations = None, None
    dataset_folder = Path(os.path.join(data_path, dataset_name))

    pkl_files = list(dataset_folder.glob("*.pkl"))
    json_files = list(dataset_folder.glob("*.json"))

    dataset_files = None
    if pkl_files:
        dataset_files = pkl_files
    elif json_files:
        dataset_files = json_files

    if dataset_files is None:
        print(f"No data found in \"{dataset_folder}\"")
        exit(1)

    loaded_data = load_datasets(dataset_files, config)
    if loaded_data is None:
        print(f"Dataset files \"{dataset_files}\" not found or failed to parse.")
        exit(1)
    gt_states, observations = loaded_data

    EstimatorClass = MPLKF
    ee = EstimationEvaluator(EstimatorClass, config, gt_states, observations)
    estimator = ee.estimator
    print(f"Loading estimator {EstimatorClass.name}")
    # Save the results as CSV
    csv_head = EstimatorClass.Parameters.param_desc
    name = f"params_{EstimatorClass.name}"

    # Xtrain = gt_states[:,:,0:9]
    # Ztrain = observations[:,:,0:3]
    Xtrain = []
    Ztrain = []
    num_trajs = gt_states.shape[0]
    num_samples = 0
    for traj_it in range(num_trajs):
        gt_traj = gt_states[traj_it, ::ee.est_step, 0:9]
        obs_traj = observations[traj_it, ::ee.est_step, 0:3]
        
        # find the first occurence of a NaN in the data, if any
        traj_len = gt_traj.shape[0]
        first_nan_it = traj_len
        for t_it in range(traj_len):
            if np.any(np.isnan(gt_traj[t_it, :])) or np.any(np.isnan(obs_traj[t_it, :])):
                first_nan_it = t_it
                break

        num_samples += first_nan_it
        # clip the data up to the first NaN (not included)
        gt_traj = gt_traj[:first_nan_it, :]
        obs_traj = obs_traj[:first_nan_it, :]
        Xtrain.append(gt_traj)
        Ztrain.append(obs_traj)

    tune_folder = os.path.join(runs_path, "tune", tune_dataset_name)
    all_tune_folders = sorted([os.path.join(tune_folder, d) for d in os.listdir(tune_folder) if os.path.isdir(os.path.join(tune_folder, d))], key=os.path.getmtime, reverse=True)
    params = load_params_from_csv([EstimatorClass], all_tune_folders)

    if params is None or EstimatorClass not in params:
        print(f"Tuned parameters not found, ending!")
        exit(1)

    params_vec = params[EstimatorClass]
    print(f"Evaluating {EstimatorClass.name} with params_vec:\n{fields(EstimatorClass.Parameters)}\n{params_vec}")
    estimator.set_parameters(EstimatorClass.Parameters(*params_vec))

# self, dim_x, dim_z, F, H, model_name='OKF', P0=1e3, Q0=1, R0=1, x0=None,
#                  init_z2x=None, loss_fun=None, optimize=True, model_files_path='models/'
    A = torch.tensor(estimator.get_A(ee.est_dt))
    H = torch.tensor(estimator.H)
    P0 = torch.tensor(estimator.params.get_P0())
    Q0 = torch.tensor(estimator.get_Q(ee.est_dt))
    R0 = torch.tensor(estimator.R)
    init_z2x = lambda z: torch.cat([z[:3], torch.zeros(estimator.nx-3)])
    # loss_fun=None means the default - sum of squared errors
    model = okf.OKF(dim_x=estimator.nx, dim_z=estimator.nz, F=A, H=H, model_name=estimator.name, P0=P0, Q0=Q0, R0=R0, init_z2x=init_z2x, optimize=True)

    # model.estimate_noise(Xtrain, Ztrain)
    okf.train(model, Ztrain, Xtrain, to_save=False)

    Qopt = model.get_Q(to_numpy=True)
    Ropt = model.get_R(to_numpy=True)

    with np.printoptions(precision=3, edgeitems=30, linewidth=100000):
        print(f"Q matrix before:\n{Q0}")
        print(f"Q matrix after:\n{Qopt}")
        print(f"R matrix before:\n{R0}")
        print(f"R matrix after:\n{Ropt}")

    print(f"Loss on train data before optimization: {ee.eval()}")
    estimator.get_Q = lambda dt: Qopt
    estimator.R = Ropt
    print(f"Loss on train data after optimization: {ee.eval()}")

    # model_before = copy.deepcopy(model)
    # loss_before = okf.test_model(model_before, Ztrain, Xtrain, loss_fun=loss_fun)
    # okf.train(model, Ztrain, Xtrain, n_epochs=10, best_valid_loss=loss_before, to_save=False)
    # loss = okf.test_model(model, Ztrain, Xtrain, loss_fun=loss_fun)
    # print(f"Loss on train data before optimization: {loss_before}")
    # print(f"Loss on train data after optimization: {loss}")

    # Qopt = OKF.get_SPD(model.Q_D, model.Q_L)
    # Ropt = OKF.get_SPD(model.R_D, model.R_L)

    # print(f"Loss on train data before optimization: {ee.eval()}")
    # estimator.get_Q = lambda dt: Qopt.detach().numpy()
    # estimator.R = Ropt.detach().numpy()
    # print(f"Loss on train data after optimization: {ee.eval()}")
