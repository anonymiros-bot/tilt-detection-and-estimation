import os
import pandas as pd
import numpy as np

from estimators.tbukf import TBUKF
from estimators.tbekf import TBEKF
from estimators.zlkf import ZLKF
from estimators.zlkf_bdc import ZLKF_BDC
from estimators.mplkf import MPLKF
from estimators.mplkf_bdc import MPLKF_BDC
from estimators.mp1lkf import MP1LKF
from estimators.mp1lkf_bdc import MP1LKF_BDC
from estimators.ekf_tilt import EKF_tilt
from estimators.ekf_tilt_bdc import EKF_tilt_BDC
from estimators.posekf import PoseKF
try:
    from estimators.mpmhe import MPMHE
    from estimators.se3mhe import SE3MHE
    ACADOS_AVAILABLE = True
except ImportError:
    MPMHE = None
    SE3MHE = None
    ACADOS_AVAILABLE = False


kf_estimator_classes = (
            MP1LKF,
            MP1LKF_BDC,
            MPLKF,
            MPLKF_BDC,
            ZLKF,
            ZLKF_BDC,
            PoseKF,
            EKF_tilt,
            EKF_tilt_BDC,
            TBEKF,
            TBUKF,
            )


all_estimator_classes = list(kf_estimator_classes)
if ACADOS_AVAILABLE:
    all_estimator_classes.extend([MPMHE, SE3MHE])
all_estimator_classes = tuple(all_estimator_classes)

def est_name_to_class(est_name: str, est_classes):
    for est_class in est_classes:
        if est_class.name == est_name:
            return est_class


def load_single_params_from_csv(estimator_class, folders):
    # Save the results as CSV
    csv_head = estimator_class.Parameters.param_desc()
    name = f"params_{estimator_class.name}"

    df = None
    for folder in folders:
        fname = os.path.join(folder, "csv", name + ".csv")
        if os.path.isfile(fname):
            df = pd.read_csv(fname)
            print(f"Using tuned parameter values from {fname}")
            break

    if df is None:
        print(f"No tuned parameters found, skipping!")
        return None

    param_vec = np.zeros((len(csv_head),))
    for it in range(len(csv_head)):
        param_vec[it] = df[csv_head[it]].iloc[0]
    return param_vec


def load_params_from_csv(estimator_classes, folders, bdc_from_anal: bool = False, ukf_from_ekf: bool = False, est_dt=None):
    params = dict()
    print(f"Loading tuned parameters from folders {folders}")
    for EstimatorClass in estimator_classes:
        print(f"Loading parameters for estimator {EstimatorClass.name}")

        param_vec = None
        if bdc_from_anal and hasattr(EstimatorClass, "is_bdc") and EstimatorClass.is_bdc:
            if not hasattr(EstimatorClass.Parameters, "initializable_from"):
                print(f"Cannot initialize {EstimatorClass} using analytic parameters - {EstimatorClass} does not specify \"initializable_from\"!")
            elif est_dt is None:
                print(f"Cannot initialize {EstimatorClass} using analytic parameters - est_dt must be a number!")
            else:
                print(f"Initializing parameters for BDC estimator {EstimatorClass.name} from analytical values of {EstimatorClass.Parameters.initializable_from.name}")
                param_vec_anal = load_single_params_from_csv(EstimatorClass.Parameters.initializable_from, folders)
                if param_vec_anal is not None:
                    param_vec = EstimatorClass.Parameters.from_anal(param_vec_anal[np.newaxis, :], est_dt).to_vec()
                    param_vec = np.asarray(param_vec).ravel()
                else:
                    param_vec = None

        if ukf_from_ekf and hasattr(EstimatorClass, "is_ukf") and EstimatorClass.is_ukf:
            if not hasattr(EstimatorClass.Parameters, "initializable_from"):
                print(f"Cannot initialize {EstimatorClass} using EKF parameters - {EstimatorClass} does not specify \"initializable_from\"!")
            elif est_dt is None:
                print(f"Cannot initialize {EstimatorClass} using EKF parameters - est_dt must be a number!")
            else:
                print(f"Initializing parameters for UKF estimator {EstimatorClass.name} from analytical values of {EstimatorClass.Parameters.initializable_from.name}")
                param_vec_ekf = load_single_params_from_csv(EstimatorClass.Parameters.initializable_from, folders)
                if param_vec_ekf is not None:
                    param_vec = EstimatorClass.Parameters.from_ekf(param_vec_ekf[np.newaxis, :], est_dt).to_vec()
                    param_vec = np.asarray(param_vec).ravel()
                else:
                    param_vec = None

        else:
            param_vec = load_single_params_from_csv(EstimatorClass, folders)

        if param_vec is None:
            print(f"Failed to load parameters for estimator {EstimatorClass.name}")
            continue
        params[EstimatorClass] = param_vec
    return params


def params_from_log_scale(params_vec_raw):
    return 10.0**params_vec_raw.astype(float)


def params_to_log_scale(params_vec_raw):
    return np.log10(params_vec_raw.astype(float))
