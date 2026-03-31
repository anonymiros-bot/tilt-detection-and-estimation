#!/usr/bin/env python3
import numpy as np
import yaml

import cma

import os
import datetime
import argparse
from pathlib import Path
# Related third party imports
import pandas as pd
from pprint import pprint

# Local application/library specific imports

from impl.utils import *
from impl.data_loader import load_datasets
from impl.estimation_evaluator import EstimationEvaluator


def tune_estimator(EstimatorClass, config, sim_states, observations, tune_folder, x0_raw=None, do_plot=False):
    print(f"Tuning estimator {EstimatorClass.name}")
    x0_specified = x0_raw is not None

    ee = EstimationEvaluator(EstimatorClass, config, sim_states, observations)
    x0 = (EstimatorClass.Parameters.ub + EstimatorClass.Parameters.lb)/2
    if x0_specified:
        x0 = x0_raw

    logarithmic_scaling = config["tuning"]["logarithmic_scaling"]

    ub = EstimatorClass.Parameters.ub
    lb = EstimatorClass.Parameters.lb
    constraints = lambda x : -x # shall be <= 0, i.e. x >= 0
    if logarithmic_scaling:
        print("Using logarithmic scale of optimization parameters")
        ub = params_to_log_scale(ub)
        lb = params_to_log_scale(lb)
        if not x0_specified:
            x0 = (ub+lb)/2
        constraints = cma.evolution_strategy.no_constraints

    sigma0 = (ub[0] - lb[0])/4
    if x0_specified:
        # for logarithmic scaling, just reduce the sigma to a more local search
        if logarithmic_scaling:
            sigma0 = sigma0/4
        # for normal-scale optimization, we need to ensure that the parameter values don't reach into negative numbers
        else:
            sigma0 = np.zeros_like(x0)
            for it in range(len(x0)):
                # ensure that x0 > 0
                if x0[it] < 0:
                    x0[it] = -x0[it]

                # If x0 is specified, it may be outside the range of the parameters for some fckin reason... adjust the bounds if necessary
                x = x0[it]
                if x > ub[it]:
                    ub[it] = 10.0**np.ceil(np.log10(x))
                if x < lb[it]:
                    lb[it] = 10.0**np.floor(np.log10(x))

                # calculate sigma0 so that the optimizer doesn't try to go over the bounds
                ub_dist = ub[it] - x
                lb_dist = x - lb[it]
                sigma = np.min([ub_dist, lb_dist])/2
                sigma0[it] = sigma
                
            sigma0 = np.min(sigma0)

    print(f"Initial values for {EstimatorClass.name}: {x0} with sigma0: {sigma0}")

    # Save the results as CSV
    if not os.path.exists(tune_folder):
        os.makedirs(tune_folder)
    csv_folder = os.path.join(tune_folder, "csv")
    if not os.path.exists(csv_folder):
        os.makedirs(csv_folder)

    cmaes_folder = os.path.join(tune_folder, f"outcmaes_{EstimatorClass.name}/")
    options = {'verb_filenameprefix': cmaes_folder, 'tolfun': 1e-7, 'tolfunhist': 1e-8, 'fixed_variables': {}}
    if logarithmic_scaling:
        x_best, es = cma.fmin2(ee, x0=x0, sigma0=sigma0, eval_initial_x=x0_specified, options=options)
        f_best = es.result[1]
        params_vec = params_from_log_scale(x_best)
    else:
        x_best, es = cma.fmin_con2(ee, x0=x0, sigma0=sigma0, constraints=constraints, eval_initial_x=x0_specified, options=options)
        f_best = es.result[1]
        params_vec = x_best
    pprint(es.result._asdict(), width=1000)
    # if do_plot:
    #     es.plot()  # see below

    print(f"Best value for estimator {EstimatorClass.name} found:\n\tf(x) = {f_best}\nObserved at:")
    for it in range(len(EstimatorClass.Parameters.param_desc())):
        param_name = EstimatorClass.Parameters.param_desc()[it]
        print(f"\t{param_name}:\t{params_vec[it]}")

    csv_head = EstimatorClass.Parameters.param_desc()
    name = f"params_{EstimatorClass.name}"
    df = pd.DataFrame(np.zeros((1, len(csv_head))), columns=csv_head)
    ee.logarithmic_scaling = False
    df["loss"] = ee(params_vec)
    ee.loss_regularization = False
    df["mae"] = ee(params_vec)
    for it in range(len(csv_head)):
        df[csv_head[it]] = params_vec[it]
    df.to_csv(os.path.join(csv_folder, name + ".csv"))
    return f_best, params_vec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
                        prog="tune_estimators",
                        description="This program tunes the selected estimators using the selected data.",
                        epilog="Good luck!")

    estimator_names = [est.name for est in all_estimator_classes]

    parser.add_argument("--config_path", type=str, help="path to the YAML config file", default="config/config.yaml")
    parser.add_argument("--data_path", type=str, help="path of the \"data\" folder", default="data")
    parser.add_argument("--runs_path", type=str, help="path of the \"runs\" folder", default="runs")
    parser.add_argument("--estimators", nargs="+", help="names of the estimators to be tuned", choices=estimator_names, required=True)
    parser.add_argument("--initial_values", type=str, help="path to the folder with CSVs containing the initial values to be used for the optimization")
    parser.add_argument("--bdc_from_anal", type=bool, help="if specified, the BDC filter variants will be initialized from values of the analytic variants of the filter")
    parser.add_argument("--ukf_from_ekf", type=bool, help="if specified, the UKF filter variants will be initialized from values of the EKF variants of the filter (if applicable)")
    parser.add_argument("--log_scale_params", help="if specified, the parameters of the filters will be optimized logarithmically scaled", action="store_true")
    parser.add_argument("--loss_regularization", help="if specified, the optimization loss function will include a parameter regularization term", action="store_true")
    parser.add_argument("--loss_posvelacc", help="if specified, the loss and MAE will use the position, velocity, and acceleration as opposed to only position and velocity", action="store_true")
    parser.add_argument("--dataset", type=str, help="name of the dataset within the \"../data\" folder to be used for the tuning", required=True)
    parser.add_argument("--tuning_name", type=str, help="name under which to save the results of the tuning")
    parser.add_argument("--plot_results", help="if true, the tuning process will be plotted", action="store_true")

    args = parser.parse_args()

    data_path = args.data_path
    runs_path = args.runs_path
    selected_estimators = args.estimators
    initial_values_folder = args.initial_values
    dataset_name = args.dataset
    tuning_name = args.tuning_name
    do_plot = args.plot_results

    bdc_from_anal = args.bdc_from_anal
    if args.bdc_from_anal is not None and args.initial_values is None:
        parser.error("--bdc_from_anal requires --initial_values")

    ukf_from_ekf = args.ukf_from_ekf
    if args.ukf_from_ekf is not None and args.initial_values is None:
        parser.error("--ukf_from_ekf requires --initial_values")


    ## | --------------------- Load the config -------------------- |
    with open(args.config_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    config["tuning"]["logarithmic_scaling"] = args.log_scale_params
    config["tuning"]["loss"]["use_posvelacc"] = args.loss_posvelacc
    config["tuning"]["loss"]["regularize"] = args.loss_regularization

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

    ## | -------------- Parse the selected estimators ------------- |
    estimator_classes = list()
    for est_name in selected_estimators:
        estimator_classes.append(est_name_to_class(est_name, all_estimator_classes))

    ## | ---------------- Create the output folder ---------------- |
    tune_date_folder = str(datetime.datetime.now().strftime("%Y-%m-%d_%H:%M"))
    if tuning_name is None:
        tuning_name = tune_date_folder
    tune_folder = os.path.join(runs_path, "tune", dataset_name, tuning_name)

    ## | ----------------- Load the initial values ---------------- |
    initial_values = dict()

    if initial_values_folder is not None:

        # the estimation dt is required to construct the BDC matrix from the analytical
        est_step = config['observation_space']['downsample_step']
        observation_dt = config['observation_space']['dt']
        est_dt = est_step*observation_dt

        initial_values = load_params_from_csv(estimator_classes, [initial_values_folder], bdc_from_anal=bdc_from_anal, ukf_from_ekf=ukf_from_ekf, est_dt=est_dt)

    ## | ------------------------- TUNE!! ------------------------- |
    results = dict()
    for EstimatorClass in estimator_classes:
        x0 = None
        if EstimatorClass in initial_values:
            x0 = initial_values[EstimatorClass]
        f_best, x_best = tune_estimator(EstimatorClass, config, sim_states, observations, tune_folder, x0, do_plot=do_plot)
        results[EstimatorClass] = (f_best, x_best)

    ## | ------------------ Print out the results ----------------- |
    for EstimatorClass in estimator_classes:
        f_best, x_best = results[EstimatorClass]

        est_name = EstimatorClass.name
        print(f"{est_name:^10}\t|", end='')
        for it in range(len(EstimatorClass.Parameters.param_desc())):
            param_name = EstimatorClass.Parameters.param_desc()[it]
            print(f"{param_name:^10}|", end='')
        print(f"\n", end='')
        print(f"{f_best:^10}\t|", end='')
        for it in range(len(EstimatorClass.Parameters.param_desc())):
            print(f"{x_best[it]:^10}|", end='')
        print(f"\n", end='')

    os.system("paplay $BEEP")
