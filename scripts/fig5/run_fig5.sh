#!/bin/bash
# Time-accuracy experiment (ADSampling Figure 5 style) on one Harmony cluster.
# For every dataset, k in {20,100}, interface and nprobe (30 per dataset and k,
# from pilot_nprobe.sh) it launches one Harmony run with --no_save_index.
#
# Interfaces (name = flag + layout):
#   baseline-hybrid     --baseline        2x2  (team 2, group 2, block 2)  Harmony
#   baseline-dimension  --baseline        1x4  (team 1, group 2, block 2)  Harmony-dimension
#   baseline-vector     --baseline        4x1  (team 4, group 4, block 2)  Harmony-vector
#   adsampling          --adsampling      2x2
#   adsampling-single   --adsampling-single 2x2
#
# usage: [WORKERS="vdb7 vdb8 vdb9 vdb10"] [STAMP=YYYYMMDDHHMM] run_fig5.sh DATASET [DATASET ...]
#   WORKERS  the four worker hosts (default vdb2 vdb3 vdb4 vdb5); this host is the master
#   STAMP    reuse an earlier run's timestamp to resume it: runs whose log already
#            holds a result line are skipped
#   KS / IFACES  override the k list / interface list (for smoke tests)
# Output, one folder per interface: ~/expirementresult/<STAMP>-fig5-<interface>/
#   logs/<ds>_k<k>_np<nprobe>.log, measurements/*.csv, env.txt, config.txt
# Progress: ~/expirementresult/<STAMP>-fig5.progress (one line per finished run)
# Run it detached so it survives logouts:  nohup run_fig5.sh sift deep > ~/fig5.out 2>&1 &
[ $# -gt 0 ] || { echo "usage: run_fig5.sh DATASET [DATASET ...]"; exit 1; }
cd ~/Harmony-main || exit 1
DATA=/home/ubuntu/Dataset
WORKERS=${WORKERS:-"vdb2 vdb3 vdb4 vdb5"}
KS=${KS:-"20 100"}
IFACES=${IFACES:-"baseline-hybrid baseline-dimension baseline-vector adsampling adsampling-single"}
STAMP=${STAMP:-$(TZ=America/Toronto date +%Y%m%d%H%M)}
RES=~/expirementresult
PROG=$RES/${STAMP}-fig5.progress
BIN=release/bin/query
LIB=release/lib/libfaiss.so
HOSTS="localhost,$(echo $WORKERS | tr ' ' ',')"
M="mpirun -n 5 -bind-to none --host $HOSTS"

iface_args () {
  case $1 in
    baseline-hybrid)    echo "--baseline --team 2 --group 2 --block 2" ;;
    baseline-dimension) echo "--baseline --team 1 --group 2 --block 2" ;;
    baseline-vector)    echo "--baseline --team 4 --group 4 --block 2" ;;
    adsampling)         echo "--adsampling --team 2 --group 2 --block 2" ;;
    adsampling-single)  echo "--adsampling-single --team 2 --group 2 --block 2" ;;
    *) return 1 ;;
  esac
}

# --- checks before anything runs ---
for i in $IFACES; do iface_args $i > /dev/null || { echo "unknown interface $i"; exit 1; }; done
for ds in "$@"; do
  for k in $KS; do
    [ -f $DATA/$ds/result/groundtruth_$k.bin ] || { echo "missing $ds groundtruth_$k.bin"; exit 1; }
    [ -s $DATA/$ds/result/nprobes_k$k.txt ] || { echo "missing $ds nprobes_k$k.txt (run pilot_nprobe.sh)"; exit 1; }
  done
done
mkdir -p $RES
ENV=$RES/${STAMP}-fig5.env.txt
{
  echo "master $(hostname), workers: $WORKERS"
  echo "binary md5 per node (query, libfaiss):"
  echo "$(hostname) $(md5sum $BIN $LIB | cut -c1-32 | tr '\n' ' ')"
  for h in $WORKERS; do
    echo "$h $(ssh -o BatchMode=yes $h "cd ~/Harmony-main && md5sum $BIN $LIB" | cut -c1-32 | tr '\n' ' ')"
  done
  echo "groundtruth md5:"
  for ds in "$@"; do for k in $KS; do md5sum $DATA/$ds/result/groundtruth_$k.bin; done; done
  echo "nprobes:"
  for ds in "$@"; do for k in $KS; do echo "$ds k=$k: $(cat $DATA/$ds/result/nprobes_k$k.txt)"; done; done
} > $ENV
nodes=$(( $(echo $WORKERS | wc -w) + 1 ))
if [ "$(grep -cE '^[a-z0-9-]+ [0-9a-f]{32} [0-9a-f]{32}' $ENV)" != $nodes ] || \
   [ "$(grep -E '^[a-z0-9-]+ [0-9a-f]{32} [0-9a-f]{32}' $ENV | cut -d' ' -f2- | sort -u | wc -l)" != 1 ]; then
  echo "BINARY MISMATCH or unreachable worker, see $ENV"; exit 1
fi

total=0
for ds in "$@"; do for k in $KS; do total=$(( total + $(wc -w < $DATA/$ds/result/nprobes_k$k.txt) * $(echo $IFACES | wc -w) )); done; done
for i in $IFACES; do
  OUT=$RES/${STAMP}-fig5-$i
  mkdir -p $OUT/logs $OUT/measurements
  cp $ENV $OUT/env.txt
  echo "interface: $i ($(iface_args $i)) | datasets: $* | k: $KS | --no_save_index | workers: $WORKERS" > $OUT/config.txt
done
cp "$0" $RES/${STAMP}-fig5.run_fig5.sh
echo "$(date '+%F %T') start: $total runs, datasets: $*, k: $KS, interfaces: $IFACES" >> $PROG

n=0
for ds in "$@"; do
  for k in $KS; do
    for i in $IFACES; do
      OUT=$RES/${STAMP}-fig5-$i
      for np in $(cat $DATA/$ds/result/nprobes_k$k.txt); do
        n=$(( n + 1 ))
        log=$OUT/logs/${ds}_k${k}_np${np}.log
        if [ -f $log ] && grep -q "^recall" $log; then
          continue  # finished in an earlier attempt
        fi
        timeout 7200 $M $BIN --benchmarks_path $DATA --dataset $ds --k $k --nprobes $np --no_save_index \
            $(iface_args $i) --measurements_dir $OUT/measurements > $log 2>&1
        rc=$?
        res=$(grep -m1 "^recall" $log)
        echo "$(date '+%F %T') [$n/$total] $ds k=$k $i np=$np exit=$rc $res" >> $PROG
      done
    done
  done
done
echo "$(date '+%F %T') ALL DONE" >> $PROG
