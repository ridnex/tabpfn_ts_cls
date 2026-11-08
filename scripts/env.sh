# Shared environment setup. Source from run scripts.
export PROJ=/ibex/user/zharkyy/tabpfn_ts_cls
# Same env as the TabPFN benchmark repo (torch 2.11+cu128, tabpfn 8.1.0).
export PY=/ibex/user/zharkyy/conda-environments/tabpfn-bench/bin/python
# V100 (sm_70) is not in the cu128 build: use the cu126 env there (same tabpfn source).
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -q V100; then
    export PY=/ibex/user/zharkyy/conda-environments/tabpfn-v100/bin/python
fi
# third_party: pure-python extras installed with pip --target (TabICL prior for tsfm.distill)
export PYTHONPATH="$PROJ/src:$PROJ/third_party${PYTHONPATH:+:$PYTHONPATH}"
export TABPFN_MODEL_CACHE_DIR=/ibex/user/zharkyy/tabpfn_models
export HF_HOME=/ibex/user/zharkyy/hf_home
export XDG_CACHE_HOME=/ibex/user/zharkyy/xdg_cache
NCPU="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$NCPU" MKL_NUM_THREADS="$NCPU"
