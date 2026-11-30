#!/bin/bash
#SBATCH -A ast106
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -t 01:00:00
#SBATCH -J gridstride
#SBATCH -o gridstride.%j.out

# Submit from Tests/GPU/GridStride, in a shell with the modules of a normal
# AMReX HIP build loaded. The three revisions must already be in the
# repository; nothing is fetched here.
set -eu

export NPROC=32
./compare.sh build "USE_HIP=TRUE" \
    base=1dfb2b721f uint64=bd8c201812 localstate=e5de57e665
./compare.sh run "srun -n 1 -c 7 --gpus-per-task=1 --gpu-bind=closest" base uint64 localstate
