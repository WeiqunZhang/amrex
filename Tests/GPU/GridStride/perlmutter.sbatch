#!/bin/bash
#SBATCH -A m4546_g
#SBATCH -q regular
#SBATCH -C gpu
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
#SBATCH -J gridstride
#SBATCH -o gridstride.%j.out

# Submit from Tests/GPU/GridStride, in a shell with the modules of a normal
# AMReX CUDA build loaded. The three revisions must already be in the
# repository; nothing is fetched here.
set -eu

export NPROC=32
./compare.sh build "USE_CUDA=TRUE CUDA_ARCH=80" \
    base=1dfb2b721f uint64=bd8c201812 localstate=e5de57e665
./compare.sh run "srun -n 1 -c 32 --gpu-bind=none" base uint64 localstate
