#!/bin/bash
# 新: 整个文件都是新加的。run_suite.sh：跑 Harmony 论文第 6 章的实验。在 master 机器上运行，一次只跑一个实验。
#
# 用法：bash scripts/paperrun/run_suite.sh 数据集 [数据集 ...]
#   先编译好 release/bin/query。数据放在 $DATA/<数据集>/origin/<数据集>_base.fvecs 和 _query.fvecs
#
# 实验（SECTIONS）和论文的对应关系：
#   faiss     单机 Faiss IVF，做对比                                    6.2.1
#   even      query 均匀，每种布局 × 每个 nprobe                        6.2.1 图 6、6.3.1 时间分解、6.3.3 剪枝率
#   skew      query 不均匀，每种布局 × 每个 SKEWS，nprobe 用 NP1        6.2.2
#             （用作者的 --HardInBalance：直接指定搜哪些簇，所以 recall 没有意义，只看 QPS）
#   ablation  关掉剪枝 / 关掉异步发送 / 两个都关，布局用 LAYOUT1         6.3.2（只跑 baseline）
#   build     重新建一次索引（Harmony 和 Faiss），记下时间                6.4.1（默认不跑，只跑 baseline）
#
# 可以用环境变量改的设置：
#   HOSTS     worker 机器，例如 "vdb2 vdb3 vdb4 vdb5"；不填 = 全部在本机跑
#   WORKERS   本机跑时有几个 worker，默认 4（填了 HOSTS 就是机器数）
#   OMP_NUM_THREADS  每个 worker 几个线程。全部在本机跑时一定要设成 核数 ÷ (worker 数 + 1) 左右，
#             不设的话每个 worker 都会用上全部的核，互相抢，会慢好几倍。每台机器一个 worker 时不用设
#   DATA      数据的总目录，默认 ~/Dataset
#   K         top-k 的 k，默认 10
#   NPS       nprobe 列表，默认 "16 32 64 128"
#   LAYOUTS   布局，写成 team数x每个team的worker数，默认 "1x4 2x2 4x1"（按 WORKERS 算）
#   SKEWS     不均匀程度，默认 "0.0 0.4 0.8"（0.0 = 两半负载一样，1.0 = 全部给前一半）
#   NP1       skew 和 ablation 用的 nprobe，默认 32
#   REPS      每个实验重复几次，默认 3
#   VARIANT   方法，默认 baseline，可以写几个，会轮流跑：
#               baseline             作者原来的 Harmony
#               adsampling           加上 ADSampling
#               dade-stripe          加上 DADE，按 stripe 存放
#               dade-stripe-compact  同上，并且只传没被剪掉的向量
#             后两个要先运行 scripts/dade/pca.py 和 getEpsilon.py，并且不能用每个 team 只有 1 个 worker 的布局（会跳过）
#             每个方法后面还可以加：
#               +load-aware          按工作量把簇分给 team
#               +route               query 先去存着它最近的簇的 team（要和 +load-aware 一起用）
#               +cost-model          自动选布局。这时不看 LAYOUTS，每个 nprobe 跑一次，结果里的布局写成 auto:选中的布局
#             例如 VARIANT="baseline dade-stripe-compact dade-stripe-compact+cost-model+load-aware+route"
#             load-aware 默认用随机底库向量估计工作量；要用过去的 query，就写 EXTRA="--load_history 文件"
#             （EXTRA 每个方法都会加，所以这时 VARIANT 里只能有 +load-aware 的方法）
#   EXTRA     再加别的参数，每个方法都会加
#   NOSAVE    1 = 不把索引存到硬盘（每次都重新训练，很慢）
#   PRESUME   按几个 query 给 worker 留内存；默认 = 真实的 query 数，0 = 作者原来的 10000
#   OUT       结果文件夹；填以前的文件夹就会接着跑，已经有结果的不再跑
#
# 结果在 ~/expirementresult/<时间>-<方法>/：logs/ 每次运行的输出，measurements/*.csv，log.csv，
# env.txt 机器和版本，config.txt 这次的设置，summary.csv 汇总（extract_suite.py 生成）
[ $# -gt 0 ] || { sed -n '2,/^\[/p' "$0" | grep '^#'; exit 1; }
DATASETS="$*"
HERE=$(dirname "$(readlink -f "$0")")
REPO=$(readlink -f "$HERE/../..")
BIN=$REPO/release/bin/query
LIB=$REPO/release/lib/libfaiss.so

DATA=$(readlink -f "${DATA:-$HOME/Dataset}")
HOSTS=${HOSTS:-}
if [ -n "$HOSTS" ]; then WORKERS=$(echo $HOSTS | wc -w); else WORKERS=${WORKERS:-4}; fi
half=$(( WORKERS / 2 ))
LAYOUTS=${LAYOUTS:-"1x$WORKERS 2x$half ${WORKERS}x1"}
LAYOUT1=${LAYOUT1:-"2x$half"}
SECTIONS=${SECTIONS:-"faiss even skew ablation"}
K=${K:-10}; NPS=${NPS:-"16 32 64 128"}; NP1=${NP1:-32}; SKEWS=${SKEWS:-"0.0 0.4 0.8"}
REPS=${REPS:-3}; VARIANT=${VARIANT:-baseline}; EXTRA=${EXTRA:-}; NOSAVE=${NOSAVE:-0}; TIMEOUT=${TIMEOUT:-3600}

# ---------- Step 1：检查，有问题就不开始 ----------
[ -x "$BIN" ] || { echo "没有 $BIN，请先编译"; exit 1; }
# flags 方法 → query 的参数，例如 baseline+load-aware+route → --baseline --load-aware --load_route
flags () {
  local p
  for p in ${1//+/ }; do
    case $p in dade-stripe-compact) echo --dade-stripe --stripe_compact ;; route) echo --load_route ;; *) echo "--$p" ;; esac
  done | paste -sd' '
}
HELP=$("$BIN" --help 2>&1)
for v in $VARIANT; do
  for f in $(flags "$v"); do grep -q -- "$f " <<< "$HELP" || { echo "query 没有 $f 这个参数"; exit 1; }; done
  [[ $v == *+route* && $v != *+load-aware* ]] && { echo "$v：+route 要和 +load-aware 一起用"; exit 1; }
done
for s in $SECTIONS; do case $s in faiss|even|skew|ablation|build) ;; *) echo "没有这个实验：$s"; exit 1 ;; esac; done
for l in $LAYOUTS $LAYOUT1; do
  [[ $l =~ ^[0-9]+x[0-9]+$ ]] && [ $(( ${l%x*} * ${l#*x} )) = $WORKERS ] || { echo "布局 $l 不是 $WORKERS 个 worker"; exit 1; }
done
declare -A NQ
for ds in $DATASETS; do
  [[ $VARIANT == *dade* ]] && for f in P.fvecs LMD.fvecs E; do
    [ -e "$DATA/$ds/dade/$f" ] || { echo "没有 $DATA/$ds/dade/$f，请先运行 scripts/dade/pca.py 和 getEpsilon.py"; exit 1; }
  done
  for f in base query; do [ -f "$DATA/$ds/origin/${ds}_$f.fvecs" ] || { echo "没有 $DATA/$ds/origin/${ds}_$f.fvecs"; exit 1; }; done
  q=$DATA/$ds/origin/${ds}_query.fvecs
  d=$(od -An -t d4 -N4 "$q" | tr -d ' ')
  NQ[$ds]=$(( $(stat -Lc %s "$q") / (4 * (d + 1)) ))
  for l in $LAYOUTS $LAYOUT1; do
    [ $(( d % ${l#*x} )) = 0 ] || { echo "$ds 的维度 $d 不能平均分给布局 $l 的 ${l#*x} 个 worker"; exit 1; }
    [ $(( ${NQ[$ds]} % WORKERS )) = 0 ] || { echo "$ds 的 ${NQ[$ds]} 个 query 不能平均分成 $WORKERS 份"; exit 1; }
  done
done

# ---------- Step 2：准备结果文件夹，记下设置和环境 ----------
OUT=${OUT:-$HOME/expirementresult/$(date +%Y%m%d%H%M%S)-$(echo $VARIANT | tr ' ' ',' | cut -c1-80)}
mkdir -p "$OUT/logs" && OUT=$(readlink -f "$OUT") || exit 1
echo "$(date '+%F %T') datasets=[$DATASETS] sections=[$SECTIONS] k=$K nprobes=[$NPS] layouts=[$LAYOUTS] layout1=$LAYOUT1 np1=$NP1 skews=[$SKEWS] reps=$REPS variant=[$VARIANT] extra=[$EXTRA] nosave=$NOSAVE presume=${PRESUME:-nq} workers=$WORKERS hosts=[$HOSTS] data=$DATA" >> "$OUT/config.txt"
{
  echo "== $(date '+%F %T')"
  echo "commit: $(git -C "$REPO" log -1 --format='%h %s' 2> /dev/null || echo 不是git仓库) $(git -C "$REPO" status --short 2> /dev/null | grep -q . && echo '(有未提交的改动)')"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) x $(nproc)"
  echo "md5 (query, libfaiss):"
  sums=$(md5sum "$BIN" "$LIB" | cut -c1-32 | tr '\n' ' ')
  echo "$(hostname) $sums"
} >> "$OUT/env.txt"
MPI="mpirun -n $(( WORKERS + 1 )) --bind-to none"
if [ -n "$HOSTS" ]; then
  # 每台机器的程序必须一样
  for h in $HOSTS; do
    s=$(ssh -n -o BatchMode=yes "$h" "md5sum '$BIN' '$LIB'" | cut -c1-32 | tr '\n' ' ')
    echo "$h $s" >> "$OUT/env.txt"
    [ "$s" = "$sums" ] || { echo "$h 上的程序和本机不一样，或者连不上，见 $OUT/env.txt"; exit 1; }
  done
  MPI="$MPI --mca plm_rsh_no_tree_spawn 1 --host localhost,$(echo $HOSTS | tr ' ' ',')"
fi
echo "结果文件夹：$OUT"

# ---------- Step 3：运行一次的函数 ----------
FAILED=0
# launch 日志文件 完成标志 完成标志的行数 命令...    先写进 .tmp，跑完再改名，所以中断的日志不会被当成结果
launch () {
  local log=$1 mark=$2 need=$3; shift 3
  [ "$(grep -ac "^$mark" "$log" 2> /dev/null)" = "$need" ] && return
  mkdir -p "$(dirname "$log")"
  local t0=$(date +%s)
  { echo "CMD $*"; timeout "$TIMEOUT" "$@"; } > "$log.tmp" 2>&1 < /dev/null
  local rc=$?
  mv "$log.tmp" "$log"
  echo "$(date +%T) $(basename "$(dirname "$log")")/$(basename "$log" .log) rc=$rc $(( $(date +%s) - t0 ))s $(grep -a "^$mark" "$log" | grep -oE '(nprobe|qps|recall|busy_skew)=[^ ]+' | paste -sd' ')"
  if [ "$(grep -ac "^$mark" "$log")" != "$need" ]; then
    FAILED=$(( FAILED + 1 )); echo "  没有结果，日志 $log 里的报错："
    { grep -aiE "error|too small|abort|killed|terminate|what\(\)" "$log" || tail -4 "$log"; } | head -4 | cut -c1-200
  fi
}
SAVE=""; [ "$NOSAVE" = 1 ] && SAVE="--no_save_index"
# faiss 数据集 实验名 文件名里的nprobe 第几次 nprobe列表 [更多参数]
faiss () {
  local ds=$1 name=$2 tag=$3 rep=$4 nps=$5; shift 5
  launch "$OUT/logs/$ds/${name}_single_np${tag}_k${K}_r$rep.log" HFAISS "$(echo $nps | wc -w)" \
    mpirun -n 1 --bind-to none "$BIN" --benchmarks_path "$DATA" --dataset "$ds" --k "$K" --nprobes $nps \
    --run_faiss --verbose --csv "$OUT/log_faiss.csv" "$@"
}
# harmony 方法 数据集 实验名 布局 nprobe 第几次 [更多参数]
# 布局 TxS：T 个 team，每个 team S 个 worker；group 数 = T，block 数 = S，这样每个 worker 每一步都有 block 可算。
# 布局写 auto 时由 --cost-model 来选
harmony () {
  local v=$1 ds=$2 name=$3 lay=$4 np=$5 rep=$6; shift 6
  local nq=${NQ[$ds]} T=${lay%x*} S=${lay#*x}
  [[ $v == *+cost-model* && $lay != auto ]] && return  # 它自己选布局，只跑 auto 那一次
  [[ $v != *+cost-model* && $lay = auto ]] && return
  [[ $v == dade* && $S = 1 ]] && return                # 每个 team 只有 1 个 worker，没有 stripe 可分
  [ "$v" = baseline ] || name=$name@$v                 # 日志名里写上方法，不同方法可以放在同一个结果文件夹
  local layout="--team $T --group $T --block $S" need=$nq
  [ "$lay" = auto ] && layout=""
  # stripe 时每个 stripe 都要留一份 top-k，所以 team 里 worker 多、k 大时要多留一些（worker 按 k=100 留内存）
  [[ $v == dade* && $lay != auto ]] && need=$(( (S * (nq / T) * K + 99) / 100 ))
  local pn=${PRESUME:-$(( need > nq ? need : nq ))}
  launch "$OUT/logs/$ds/${name}_${lay}_np${np}_k${K}_r$rep.log" HSTATS 1 \
    $MPI "$BIN" --benchmarks_path "$DATA" --dataset "$ds" --k "$K" --nprobes "$np" $(flags "$v") \
    $layout --presume_nq "$pn" \
    --csv "$OUT/log.csv" --measurements_dir "$OUT/measurements" --result_diag "$@" $EXTRA
}

# ---------- Step 4：跑实验。每一次重复里各种布局轮流跑，机器忽快忽慢时影响比较平均 ----------
for ds in $DATASETS; do
  for rep in $(seq "$REPS"); do
    for s in $SECTIONS; do
      case $s in
        faiss)
          faiss "$ds" faiss 0 "$rep" "$NPS" --cache $SAVE ;;
        even)
          for np in $NPS; do for l in $LAYOUTS auto; do for v in $VARIANT; do
            harmony "$v" "$ds" even "$l" "$np" "$rep" --cache $SAVE
          done; done; done ;;
        skew)
          for w in $SKEWS; do for l in $LAYOUTS auto; do for v in $VARIANT; do
            harmony "$v" "$ds" "skew$w" "$l" "$NP1" "$rep" --cache $SAVE --HardInBalance --HardInBalanceTeam 2 --HardInBalanceTeamRatio "$w"
          done; done; done ;;
        ablation)
          harmony baseline "$ds" noprune "$LAYOUT1" "$NP1" "$rep" --cache $SAVE --disablePruning
          harmony baseline "$ds" blocksend "$LAYOUT1" "$NP1" "$rep" --cache $SAVE --blockSend
          harmony baseline "$ds" noopt "$LAYOUT1" "$NP1" "$rep" --cache $SAVE --disablePruning --blockSend ;;
        build)
          harmony baseline "$ds" build "$LAYOUT1" "$NP1" "$rep" --no_save_index --verbose
          # Faiss 看到已有的索引就会直接加载，所以给它一个没有索引的目录
          mkdir -p "$OUT/build_data/$ds/result"
          ln -sfn "$DATA/$ds/origin" "$OUT/build_data/$ds/origin"
          ln -sf "$DATA/$ds/result/groundtruth_$K.bin" "$OUT/build_data/$ds/result/"
          DATA=$OUT/build_data faiss "$ds" build "$NP1" "$rep" "$NP1" --no_save_index ;;
      esac
    done
  done
done

# ---------- Step 5：汇总 ----------
python3 "$HERE/extract_suite.py" "$OUT"
echo "$(date '+%F %T') 完成，失败 $FAILED 个 → $OUT"
[ "$FAILED" = 0 ]
