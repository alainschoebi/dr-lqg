#!/bin/bash

# ETH proxy
module load eth_proxy

# Environment and conda
source ~/.bashrc
conda activate dr_lqg

# Output directory
OUT_DIR=/cluster/scratch/$USER/dr-lqg-out

# Create folder if it doesn't exist
mkdir -p "$OUT_DIR"
