# Configurations of the midpoint pilot decoding runs (sourced by the job scripts; paths relative to xtaldist_inv).
# MODE=test: state/results under midpoint/test/, row sets m2/sets/m2_test{all,0,1,2}.npy
# MODE=full: state/results under midpoint/m2, midpoint/m3, row sets m2/sets/m2_{all,c0..c24}.npy
MODE=${MODE:?MODE=test|full}
M=midpoint
if [ "$MODE" = test ]; then R2=$M/test/m2; R3=$M/test/m3; ALLC=testall; CELLS_CPU="test0 test1 test2"
else R2=$M/m2; R3=$M/m3; ALLC=all; CELLS_CPU="$(seq -s ' ' -f 'c%g' 0 24)"; fi
SEEDS_D=$R3/seeds_d.pkl
setcfg () {  # $1 config name
  export IDX=$M/m2/sets/m2_ PARQUET=$M/m2/m2_gt.parquet RETR=1 TOPK=25
  unset SEEDS
  case $1 in
    m2p) export CACHE=$M/m2/m2_cache.h5 STATE=$R2/st_plain OUT=$R2/res_plain ;;
    m2o) export CACHE=$M/m2/m2_cache.h5 STATE=$R2/st_orc   OUT=$R2/res_orc ;;
    m3a) export CACHE=$M/m3/cache_a.h5  STATE=$R3/st_a     OUT=$R3/res_a ;;
    m3b) export CACHE=$M/m3/cache_b.h5  STATE=$R3/st_b     OUT=$R3/res_b ;;
    m3c) export CACHE=$M/m3/cache_b.h5  STATE=$R3/st_c     OUT=$R3/res_c TOPK=40 ;;
    m3d) export CACHE=$M/m3/cache_b.h5  STATE=$R3/st_c     OUT=$R3/res_d TOPK=40 SEEDS=$SEEDS_D ;;
    *) echo "unknown config $1"; return 1 ;;
  esac
}
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
RUN=$M/run_mid.sh
