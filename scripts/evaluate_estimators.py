#!/usr/bin/env python3
import numpy as np
from scipy.spatial.transform import Rotation as R
import yaml
import os
import datetime
import argparse
from pathlib import Path

from impl.data_loader import load_datasets
from impl.simulation_evaluator import *
from impl.estimation_evaluator import *
from impl.plotting import *
from impl.utils import *


def mae_nansafe(gt, est):
    rmses = np.linalg.norm(gt - est, axis=1)
    return np.mean(rmses[np.logical_not(np.isnan(rmses))])


def eval_estimator(EstimatorClass, param_vec, config, sim_states, observations, eval_folder, plot_trajectories):

    print(f"Evaluating estimator: {EstimatorClass.name} with parameters: {param_vec}")
    cur_eval_folder = os.path.join(eval_folder, f"{EstimatorClass.name}")
    if not os.path.exists(cur_eval_folder):
        os.makedirs(cur_eval_folder)
        os.makedirs(cur_eval_folder + "/csv")
        os.makedirs(cur_eval_folder + "/states")

    ee = EstimationEvaluator(EstimatorClass, config, sim_states, observations)
    mae = ee(param_vec)
    est_states = ee.est_states
    print(f"Estimator: {EstimatorClass.name}, parameters: {param_vec}, MAE: {mae}")

    pos_mae_sum = 0
    vel_mae_sum = 0
    acc_mae_sum = 0
    posvel_mae_sum = 0
    tot_mae_sum = 0
    for traj_id in range(ee.n_envs):
        gt_pos = sim_states[traj_id,::ee.est_step,0:3]
        est_pos = est_states[traj_id,:,0:3]
        pos_mae_sum += mae_nansafe(gt_pos, est_pos)

        gt_vel = sim_states[traj_id,::ee.est_step,3:6]
        est_vel = est_states[traj_id,:,3:6]
        vel_mae_sum += mae_nansafe(gt_vel, est_vel)

        gt_posvel = sim_states[traj_id,::ee.est_step,0:6]
        est_posvel = est_states[traj_id,:,0:6]
        posvel_mae_sum += mae_nansafe(gt_posvel, est_posvel)

        gt_acc = sim_states[traj_id,::ee.est_step,6:9]
        if EstimatorClass.has_acceleration:
            est_acc = est_states[traj_id,:,6:9]
            acc_mae_sum += mae_nansafe(gt_acc, est_acc)

            gt_state = sim_states[traj_id,::ee.est_step,0:9]
            est_state = est_states[traj_id,:,0:9]
            tot_mae_sum += mae_nansafe(gt_state, est_state)
    pos_mae = pos_mae_sum/float(ee.n_envs)
    vel_mae = vel_mae_sum/float(ee.n_envs)
    acc_mae = acc_mae_sum/float(ee.n_envs)
    posvel_mae = posvel_mae_sum/float(ee.n_envs)
    tot_mae = tot_mae_sum/float(ee.n_envs)

    if not EstimatorClass.has_acceleration:
        acc_mae = np.nan
        tot_mae = np.nan

    pos_delay = ee.calc_pos_delay()
    vel_delay = ee.calc_vel_delay()
    tot_delay = ee.calc_tot_delay()

    print(f"Position MAE:       {pos_mae}m")
    print(f"Velocity MAE:       {vel_mae}m/s")
    print(f"Acceleration MAE:   {acc_mae}m/s")
    print(f"Pos+vel MAE:        {posvel_mae}m/s")
    print(f"Total MAE:          {tot_mae} (position, velocity, acceleration)")
    print(f"Position delay: {pos_delay*1000:.1f}ms")
    print(f"Velocity delay: {vel_delay*1000:.1f}ms")
    print(f"Total delay:    {tot_delay*1000:.1f}ms (position and velocity together)")

    # some plotting
    for traj_id in plot_trajectories:
        cur_sim_states = sim_states[traj_id,::ee.est_step,:]
        cur_est_states = est_states[traj_id,:,:]
        mask1 = np.logical_not(np.any(np.isnan(cur_sim_states), axis=1))
        mask2 = np.logical_not(np.any(np.isnan(cur_est_states), axis=1))
        mask = np.logical_and(mask1, mask2)
        cur_sim_states = cur_sim_states[mask, :]
        cur_est_states = cur_est_states[mask, :]

        sim_df = sim_states2pd(cur_sim_states)
        est_df = est_states2pd(cur_est_states, EstimatorClass().state_desc)
        name = "sim_traj_" + str(traj_id)# + "__" + name
        sim_df.to_csv(cur_eval_folder + "/csv/" + name + ".csv")
        name = "est_traj_" + str(traj_id)# + "__" + name
        est_df.to_csv(cur_eval_folder + "/csv/" + name + ".csv")
        name = "traj_" + str(traj_id)# + "__" + name
        plot_states(sim_df, est_df, cur_eval_folder + "/states/" + name + ".png")

    ret = dict()
    ret["pos_mae"] = pos_mae
    ret["vel_mae"] = vel_mae
    ret["acc_mae"] = acc_mae
    ret["posvel_mae"] = posvel_mae
    ret["tot_mae"] = tot_mae
    ret["pos_delay"] = pos_delay
    ret["vel_delay"] = vel_delay
    ret["tot_delay"] = tot_delay

    return ret


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
                        prog="tune_estimators",
                        description="This program tunes the selected estimators using the selected data.",
                        epilog="Good luck!")

    estimator_names = [est.name for est in all_estimator_classes]

    parser.add_argument("--config_path", type=str, help="path of the YAML config file", default="config/config.yaml")
    parser.add_argument("--data_path", type=str, help="path of the \"data\" folder", default="data")
    parser.add_argument("--runs_path", type=str, help="path of the \"runs\" folder", default="runs")
    parser.add_argument("--plot_trajectories", nargs="+", help="numbers of the trajectories to be plotted", default=[])
    parser.add_argument("--estimators", nargs="+", help="names of the estimators to be tuned", choices=estimator_names, required=True)
    parser.add_argument("--tune_dataset", help="name of the dataset within the \"data\" folder that was used for the tuning", type=str, required=True)
    parser.add_argument("--eval_dataset", help="name of the dataset within the \"data\" folder to be used for the evaluation", type=str, required=True)

    args = parser.parse_args()

    config_file_path = args.config_path
    data_path = args.data_path
    runs_path = args.runs_path
    selected_estimators = args.estimators
    tune_dataset_name = args.tune_dataset
    eval_dataset_name = args.eval_dataset
    plot_trajectories = args.plot_trajectories

    ## | --------------------- Load the config -------------------- |
    with open(config_file_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    config["tuning"]["logarithmic_scaling"] = False
    config["tuning"]["loss"]["use_posvelacc"] = False
    config["tuning"]["loss"]["regularize"] = False

    ## | -------------------- Load the dataset -------------------- |
    sim_states, observations = None, None
    dataset_folder = Path(os.path.join(data_path, eval_dataset_name))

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

    ## | -------------- Parse the selected estimators ------------- |
    estimator_classes = list()
    for est_name in selected_estimators:
        estimator_classes.append(est_name_to_class(est_name, all_estimator_classes))

    ## | --------- Load the tuned values of the estimators -------- |
    tune_folder = os.path.join(runs_path, "tune", tune_dataset_name)
    all_tune_folders = sorted([os.path.join(tune_folder, d) for d in os.listdir(tune_folder) if os.path.isdir(os.path.join(tune_folder, d))], key=os.path.getmtime, reverse=True)
    params = load_params_from_csv(estimator_classes, all_tune_folders)

    ## | ---------------- Create the output folder ---------------- |
    cur_datetime_str = str(datetime.datetime.now().strftime("%Y-%m-%d_%H:%M"))
    eval_folder = os.path.join(runs_path, "eval", eval_dataset_name, cur_datetime_str)

    ## | ----------------------- EVALUATE!! ----------------------- |
    results = dict()
    for EstimatorClass in estimator_classes:
        if EstimatorClass not in params:
            print(f"Skipping estimator {EstimatorClass.name} (params not found)")
            continue
        param_vec = params[EstimatorClass]
        print(f"Evaluating estimator {EstimatorClass.name} with params {param_vec}")
        results[EstimatorClass.name] = eval_estimator(EstimatorClass, param_vec, config, sim_states, observations, eval_folder, plot_trajectories)

    ## | ------------------ Print out the results ----------------- |
    longest_name = max([len(EstimatorClass.name) for EstimatorClass in estimator_classes])
    est_label = "Est."

    print(f"tuned on {tune_dataset_name}, evaluated on {eval_dataset_name}")
    print(f"{est_label:{longest_name}}\t|\tpos err\t|\tvel err\t|\tacc err\t\t|\tposvel err\t|\ttot err\t")
    for EstimatorClass in estimator_classes:
        if EstimatorClass not in params:
            print(f"Skipping estimator {EstimatorClass.name} (params not found)")
            continue
        pos_mae = results[EstimatorClass.name]["pos_mae"]
        vel_mae = results[EstimatorClass.name]["vel_mae"]
        acc_mae = results[EstimatorClass.name]["acc_mae"]
        posvel_mae = results[EstimatorClass.name]["posvel_mae"]
        tot_mae = results[EstimatorClass.name]["tot_mae"]
        print(f"{EstimatorClass.name:<{longest_name}}\t|\t{pos_mae: 3.2f}m\t|\t{vel_mae:.2f}m/s\t|\t{acc_mae:.1f}m/s^2\t|\t{posvel_mae:.3f}\t\t|\t{tot_mae:.3f}\t")

    os.system("paplay $BEEP")
