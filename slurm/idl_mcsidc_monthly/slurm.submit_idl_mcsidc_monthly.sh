#!/bin/bash
#SBATCH -J idl_mcsidc_monthly
#SBATCH -A m2637
#SBATCH -q regular
#SBATCH -t 01:00:00
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --output=/global/u1/f/feng045/program/PyFLEXTRKR-dev/slurm/idl_mcsidc_monthly/logs/log_%x_%A_%a.log
#SBATCH --array=1-14

date
ulimit -n 32000
export OMP_NUM_THREADS=1

# The line of the task file with the number of this job of the array
LINE=$(sed -n "$SLURM_ARRAY_TASK_ID"p /global/u1/f/feng045/program/PyFLEXTRKR-dev/slurm/idl_mcsidc_monthly/tasklist_idl_mcsidc_monthly.txt)
echo $LINE
# Run it: the animation, then the test that the mp4 exists; the status of the job is its status
eval "$LINE"
STATUS=$?

date
exit $STATUS
