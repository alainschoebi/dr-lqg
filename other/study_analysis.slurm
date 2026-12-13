#!/bin/bash
#SBATCH --job-name=pendulum-study-analysis # Name of the job
#SBATCH --output=log/study-analysis-%j.out # Output file (%j = job ID)
#SBATCH --error=log/study-analysis-%j.err  # Error file
#SBATCH --time=4:00:00                     # Max walltime
#SBATCH --cpus-per-task=2                  # CPUs per task
#SBATCH --mem-per-cpu=2G                  # Memory per CPU

# Setup
source "$HOME/src/dr-lqg/other/setup.sh"
echo "OUT_DIR is": $OUT_DIR

INPUT_FOLDER="$OUT_DIR/pendulum"

# Run script
cd "$HOME/src/dr-lqg" || exit 1
python -m drlqg.examples.pendulum.robust.study_analysis -i "$INPUT_FOLDER"
