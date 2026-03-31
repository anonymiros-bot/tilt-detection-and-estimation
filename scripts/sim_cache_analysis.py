#!/usr/bin/env python3

import os
import numpy as np
from scipy.spatial.transform import Rotation as R
import pickle as pkl

if __name__ == "__main__":
    cache_folder = "runs/sim_cache"
    cache_filename = os.path.join(cache_folder, "sim_states_cache.pkl")
    used_cache = False
    if not os.path.isfile(cache_filename):
        print(f"No cache file \"{cache_filename}\" found.")
        exit(1)

    try:
        with open(cache_filename, 'rb') as cache_file:
            sim_states, observations = pkl.load(cache_file)
            print(f"sim_states.shape: {sim_states.shape}")
            print(f"observations.shape: {observations.shape}")
            used_cache = True
            print(f"Found cached trajectories in \"{cache_filename}\", using those.")
    except Exception as e:
        # everything else, possibly fatal
        print("can not parse cache file "+cache_filename)
        print(e)
        exit(1)

    labels = ["p_x", "p_y", "p_z", "v_x", "v_y", "v_z"]
    for it in range(len(labels)):
        std = np.std(sim_states[:, :, it].flatten() - observations[:, :, it].flatten())
        print(f"std_{labels[it]}: {std}")

    n_trajs = sim_states.shape[0]
    ep_len = sim_states.shape[1]
    diffs = np.zeros((n_trajs * ep_len,))
    for traj_it in range(n_trajs):
        for ep_it in range(ep_len):
            gt_quat = R.from_quat(sim_states[traj_it, ep_it, 9:13])
            obs_quat = R.from_quat(observations[traj_it, ep_it, 9:13])
            diff = (gt_quat * obs_quat.inv()).magnitude()
            diffs[ep_it + traj_it * ep_len] = diff
    std = np.std(diffs) / np.pi * 180
    print(f"std_ang: {std}deg")
