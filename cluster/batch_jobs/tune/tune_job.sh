#!/bin/sh

# options preceded with #SBATCH must be before any executable commands in the script

#SBATCH --job-name=tilttune                                			# just to recognize the job in the queue overview
#SBATCH --nodes=1
#SBATCH --ntasks=1                                 						# total number of tasks (total number of srun commands)
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=2GB
#SBATCH --partition=amdlong						                      	# partition name
#SBATCH --output=cluster/batch_jobs/tune/tune.out   		    # standard output file
#SBATCH --error=cluster/batch_jobs/tune/tune.out    		    # standard error file
#SBATCH --time=48:00:00							                        # time limit

DATASET_NAME="ff_tune"

if [ $# -ge 1 ]; then
  DATASET_NAME=$1
fi

PATH_TO_REPO="$HOME/tilt-detection-and-estimation"
PATH_TO_IMG="$PATH_TO_REPO/tilttune_image.sif"

COMMAND1="$PATH_TO_REPO/run_tuning.sh"
COMMAND1_OUT="$PATH_TO_REPO/cluster/batch_jobs/tune/tune.out"

echo "running batch job"
srun --ntasks=1 --cpus-per-task=64 --mem-per-cpu=2GB --exact apptainer run --nv "$PATH_TO_IMG" "$COMMAND1" "$DATASET_NAME" > "$COMMAND1_OUT" 2>&1 &   # "&" symbol is used to run commands simultaneously
wait        # without wait command, 1. task would cancel itself, given 2. task completed successfully

echo "batch job done"
