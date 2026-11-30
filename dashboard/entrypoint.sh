#!/bin/bash --login

# Activate the conda environment
source /opt/conda/etc/profile.d/conda.sh
conda activate synapse-gui

# Give dashboard libraries that rely on Path.home() a stable home in Spin.
export HOME=/app/dashboard

# Execute the provided command
exec "$@"
