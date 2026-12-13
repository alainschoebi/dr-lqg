#!/bin/bash
#SBATCH --job-name=pendulum-study         # Name of the job
#SBATCH --output=log/study-%A_%a.out      # Output file
#SBATCH --error=log/study-%A_%a.err       # Error file
#SBATCH --time=24:00:00                    # Max walltime
#SBATCH --cpus-per-task=1                  # CPUs per task
#SBATCH --mem-per-cpu=2G                   # Memory per CPU
#SBATCH --array=1-20                       # Tasks in parallel

# Note: %A = master array job ID, %a = task ID, %j = job ID

# Setup
source "$HOME/src/dr-lqg/other/setup.sh"
echo "OUT_DIR is": $OUT_DIR

# Output folder
OUTPUT_FOLDER="$OUT_DIR/pendulum"

# Run script
cd "$HOME/src/dr-lqg" || exit 1

python -m drlqg.examples.pendulum.robust.study \
--parameters_mean ref_equal_physical_hard \
-o "$OUTPUT_FOLDER" \
--task_id "${SLURM_ARRAY_TASK_ID}" \
--initial_state_cov_std 0.01 \
--reference_cov_v_std 0.01 \
--reference_cov_w_std 0.01 \
--physical_cov_v_std 0.01 \
--physical_cov_w_std 0.01 \
--r_v_bound_min 0.01 \
--r_v_bound_max 0.1 \
--r_w_bound_min 0.01 \
--r_w_bound_max 0.1
