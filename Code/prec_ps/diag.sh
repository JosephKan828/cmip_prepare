#!/bin/sh

# This script is to calculate power spectrum of 
# daily precipitation flux data from CMIP6 dataset

# ====================================================
# Listing experiments and configuration
# ====================================================

# path and experiment configuration
DATA_DIR="/work/DATA/CMIP6/"
freq="freq_day"
variable="precipitation_flux"

# list models
model_list=($(ls $DATA_DIR/$freq/$variable/))

# experiments
EXPERIMENT="historical"