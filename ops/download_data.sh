#!/usr/bin/env bash
# 3dvheat-ext data downloader — probe mirrors, resume support, .done markers
set -u
DATA=/srv/3dvheat-ext/data
LOG=/srv/3dvheat-ext/ops/download.log
mkdir -p "$DATA" "$(dirname "$LOG")"
cd "$DATA"

dl () { # $1=url $2=outfile
  local url=$1 out=$2
  [ -f "$out.done" ] && { echo "[$(date '+%F %T')] SKIP $out (done)" >> "$LOG"; return 0; }
  echo "[$(date '+%F %T')] TRY $out <- $url" >> "$LOG"
  if curl -fL --connect-timeout 20 --retry 2 -C - -o "$out.part" "$url" >> "$LOG" 2>&1; then
    mv "$out.part" "$out"; touch "$out.done"
    echo "[$(date '+%F %T')] OK $out ($(du -h "$out" | cut -f1))" >> "$LOG"
    return 0
  fi
  echo "[$(date '+%F %T')] FAIL $out <- $url" >> "$LOG"; rm -f "$out.part"; return 1
}

# --- ScanObjectNN main_split (HF mirror; first match wins) ---
dl "https://hf-mirror.com/datasets/wangshengzhe/ScanObjectNN/resolve/main/main_split.zip" scanobjectnn_main_split.zip \
  || dl "https://hf-mirror.com/datasets/wangshengzhe/ScanObjectNN/resolve/main/h5_files.zip" scanobjectnn_h5_files.zip

# --- ShapeNetPart (probe several) ---
dl "https://hf-mirror.com/datasets/cminst/ShapeNet/resolve/main/shapenetcore_partanno_segmentation_benchmark_v0_normal.zip" shapenetpart_v0_normal.zip 
  || dl "https://shapenet.cs.stanford.edu/media/shapenetcore_partanno_segmentation_benchmark_v0.zip" shapenetpart_v0.zip \
  || dl "https://cs.stanford.edu/~ericyi/project_page/part_annotation.zip" shapenetpart_annotation.zip

# --- ShapeNet-C: Google Drive unreachable from server; will generate from
#     ShapeNetPart val via PointCloud-C corruption code (protocol-clean). ---
echo "[$(date '+%F %T')] shapenet-c: deferred -> generate via PointCloud-C corruption code" >> "$LOG"
touch "$DATA/shapenet-c.deferred"

echo "[$(date '+%F %T')] DOWNLOADER FINISHED" >> "$LOG"
