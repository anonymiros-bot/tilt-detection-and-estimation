#!/usr/bin/env python3

import os
import numpy as np
from scipy.spatial.transform import Rotation as R
import argparse
from pathlib import Path
from impl.data_loader import load_datasets
import yaml
from matplotlib import pyplot as plt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
                        prog="tune_estimators",
                        description="This program tunes the selected estimators using the selected data.",
                        epilog="Good luck!")

    parser.add_argument("--config_path", type=str, help="path to the YAML config file", default="config/config.yaml")
    parser.add_argument("--data_path", type=str, help="path of the \"data\" folder", default="data")
    parser.add_argument("--dataset", type=str, help="name of the dataset within the \"../data\" folder to be used for the tuning", required=True)

    args = parser.parse_args()

    config_file_path = args.config_path
    data_path = args.data_path
    dataset_name = args.dataset

    ## | --------------------- Load the config -------------------- |
    with open(config_file_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    ## | -------------------- Load the dataset -------------------- |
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
    sim_states, observations = loaded_data

    print(f"Number of trajectories in dataset: {sim_states.shape[0]}")
    for traj_it in range(sim_states.shape[0]):
        gt_poss = sim_states[traj_it, :, 0:3]
        obs_poss = observations[traj_it, :, 0:3]

        gt_pos = gt_poss[0, :]
        obs_pos = obs_poss[0, :]
        print(f"gt_pos: {gt_pos}, obs_pos: {obs_pos}")
        errors = np.linalg.norm(gt_poss - obs_poss, axis=1)
        valid_mask = np.logical_not(np.isnan(errors))

        error = np.linalg.norm(gt_pos - obs_pos, axis=0)
        print(f"Initial error of trajectory {traj_it} is {error}m")
        print(f"Average error of trajectory {traj_it} is {np.mean(errors[valid_mask])}m")

    init_errors = np.linalg.norm(sim_states[:, 0, 0:3] - observations[:, 0, 0:3], axis=1)
    print(f"Average initial observation error: {np.mean(init_errors)}")
    print(f"Maximal initial observation error: {np.max(init_errors)}")
    print(f"Std.dev. initial observation error: {np.std(init_errors)}")

    obs_errors = np.linalg.norm(sim_states[:, :, 0:3] - observations[:, :, 0:3], axis=2)
    valid_mask = np.logical_not(np.isnan(obs_errors))
    print(f"Average observation error: {np.mean(obs_errors[valid_mask])}")
    print(f"Median observation error: {np.median(obs_errors[valid_mask])}")
    print(f"Maximal observation error: {np.max(obs_errors[valid_mask])}")
    print(f"Std.dev. observation error: {np.std(obs_errors[valid_mask])}")

    init_vels = np.linalg.norm(sim_states[:, 0, 3:6], axis=1)
    print(f"Average initial velocity: {np.mean(init_vels)}")
    print(f"Maximal initial velocity: {np.max(init_vels)}")
    print(f"Std.dev. initial velocity: {np.std(init_vels)}")

    init_accs = np.linalg.norm(sim_states[:, 0, 6:9], axis=1)
    print(f"Average initial acceleration: {np.mean(init_accs)}")
    print(f"Maximal initial acceleration: {np.max(init_accs)}")
    print(f"Std.dev. initial acceleration: {np.std(init_accs)}")

    # labels = ["p_x", "p_y", "p_z", "v_x", "v_y", "v_z"]
    # for it in range(len(labels)):
    #     std = np.std(sim_states[:, :, it].flatten() - observations[:, :, it].flatten())
    #     print(f"std_{labels[it]}: {std}")

    # n_trajs = sim_states.shape[0]
    # ep_len = sim_states.shape[1]
    # diffs = np.zeros((n_trajs * ep_len,))
    # for traj_it in range(n_trajs):
    #     for ep_it in range(ep_len):
    #         gt_quat = R.from_quat(sim_states[traj_it, ep_it, 9:13])
    #         obs_quat = R.from_quat(observations[traj_it, ep_it, 9:13])
    #         diff = (gt_quat * obs_quat.inv()).magnitude()
    #         diffs[ep_it + traj_it * ep_len] = diff
    # std = np.std(diffs) / np.pi * 180
    # print(f"std_ang: {std}deg")
