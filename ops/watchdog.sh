#!/usr/bin/env bash
# 3dvheat-ext watchdog — disk, download liveness, auto-restart, status log
# crontab：*/30 * * * * bash /srv/3dvheat-ext/ops/watchdog.sh
#
# 2026-09-24 扩展（主链监护，ops/run_all_ext.sh）：
#   1) OOM 检测：ops/logs/*.out 出现 "CUDA out of memory" -> 写 ops/oom/<step>.oom
#      标记 + ALERT；主链对带 OOM 标记的步骤不再自动重启（防无限重启同一步）。
#   2) 主链自动重挂：ops/all_ext.done 不存在 + pgrep 找不到 [r]un_all_ext.sh
#      + 无 ALERT（无 ops/oom/*.oom 且无 ops/failed/*.failed）-> setsid 重启主链
#      （主链幂等：已完成步骤靠 .done 标记自动跳过，重挂安全）。
#      人工处置：排查后 rm 掉对应的 ops/oom/*.oom 与 ops/failed/*.failed 再等下一轮。
#
# 2026-09-25 追加（SWK 总装链监护，ops/chain_swk.sh）：
#   ops/all_k.done 不存在 + pgrep 找不到 [c]hain_swk.sh + 无 ALERT（无 ops/oom/*.oom
#   且无 ops/failed/*.failed）-> setsid 重挂 chain_swk.sh（幂等：chain_swk 内部互斥锁
#   + 子链 .done 跳过；子链失败由 chain_swk 写 ops/failed/chain_swk_<s|w|k>.failed
#   进入 ALERT 分支，人工清除标记后等下一轮重挂续链）。
#
# 2026-10-14 追加（SR/NQ/XBK 收官队列监护）：
#   三链级联 SR(run_snp_repair_queue, 等 DQ) -> NQ(run_nq_queue, 等 SR) ->
#   XBK(run_xbk_queue, 等 NQ)。10-14 上午整机重启曾因这三链无 @reboot 项而
#   全线静默（SR 死在 ep100/200），此处补监护，另配 @reboot 三条（见 crontab）。
#   终点标记：SR_k3_refresh.done / NQ_k3_refresh.done / XBK_final.done。
#   失败标记：队列脚本 FAIL 时写 ops/failed/<step>.failed，其步骤名前缀
#   SR_/NQ_/XB 归属各链，见本链失败标记则不重挂（人工排查后清除再等重挂）。
S=/srv/3dvheat-ext
ST=$S/ops/status.log
FREE=$(df --output=avail -BG /srv | tail -1 | tr -dc '0-9')
mkdir -p "$S/ops" "$S/data"
{
  echo "=== watchdog $(date '+%F %T') free=${FREE}G"
  # restart downloader if datasets incomplete and nothing is running
  if [ ! -f "$S/data/scanobjectnn_main_split.zip.done" ] && [ ! -f "$S/data/scanobjectnn_h5_files.zip.done" ] \
     && ! pgrep -f "[d]ownload_data.sh" >/dev/null \
     && ! grep -q "DOWNLOADER FINISHED" "$S/ops/download.log" 2>/dev/null; then
    echo "  downloader dead -> restart (resume)"
    setsid nohup bash "$S/ops/download_data.sh" >/dev/null 2>&1 &
  fi
  [ -f "$S/data/scanobjectnn_main_split.zip.done" ] && echo "  data: scanobjectnn OK"
  [ -f "$S/data/shapenetpart_v0.zip.done" ] && echo "  data: shapenetpart OK"
  [ -f "$S/data/shapenet-c.deferred" ] && echo "  data: shapenet-c deferred (generate later)"
  if [ "$FREE" -lt 8 ]; then echo "  ALERT: disk < 8G on /srv"; fi

  # ---- 主链监护：OOM 检测（标记失败步骤，告警但不自动重启该步） ----------------
  mkdir -p "$S/ops/oom"
  for lf in "$S"/ops/logs/*.out; do
    [ -e "$lf" ] || continue
    b=$(basename "$lf" .out)
    if grep -q "CUDA out of memory" "$lf" 2>/dev/null && [ ! -f "$S/ops/oom/$b.oom" ]; then
      touch "$S/ops/oom/$b.oom"
      echo "  ALERT: OOM in $lf -> 标记 $S/ops/oom/$b.oom（该步骤不再自动重启，人工排查后清除标记）"
    fi
  done

  # ---- 主链监护：死亡自动重挂（幂等；有 OOM/失败标记 = ALERT 状态则不重挂） ----
  # pgrep 模式 ^bash ...$ 锚定精确匹配主链进程（cmdline 恰为 bash + 脚本路径）：
  # [r] 方括号技巧只防 pgrep 自身，防不了 cmdline 含同名字符串的 ssh 包装进程；
  # 锚定后误报方向安全（最多晚一轮重挂），真双实例由主链内 flock 锁兜底。
  if [ ! -f "$S/ops/all_ext.done" ] && ! pgrep -f "^bash .*ops/run_all_ext\.sh$" >/dev/null; then
    if ls "$S"/ops/oom/*.oom >/dev/null 2>&1 || ls "$S"/ops/failed/*.failed >/dev/null 2>&1; then
      echo "  ALERT: 主链未完成但存在失败标记（ops/oom | ops/failed），不自动重挂，需人工处置"
    else
      echo "  main chain dead (no all_ext.done, no failure marks) -> restart run_all_ext.sh (idempotent)"
      setsid nohup bash "$S/ops/run_all_ext.sh" >/dev/null 2>&1 &
    fi
  fi
  [ -f "$S/ops/all_ext.done" ] && echo "  main chain: all_ext.done OK"

  # ---- SWK 总装链监护（2026-09-25 追加）：死亡自动重挂（幂等；ALERT 则不重挂） --
  # S->W->K 三链接力总装 ops/chain_swk.sh（总日志 ops/logs/chain_swk.log）：
  #   ops/all_k.done 不存在 + pgrep 找不到 [c]hain_swk.sh + 无 ALERT（无 ops/oom/*.oom
  #   且无 ops/failed/*.failed）-> setsid 重挂 chain_swk.sh。
  #   幂等安全：误重挂的并发实例被 chain_swk 内部互斥锁（ops/chain_swk.lock）挡住
  #   直接退出；各子链 .done 跳过已完成步骤；子链失败由 chain_swk 写
  #   ops/failed/chain_swk_<s|w|k>.failed 进入 ALERT 分支，人工清除后续链。
  if [ ! -f "$S/ops/all_k.done" ] && ! pgrep -f "[c]hain_swk\.sh" >/dev/null; then
    if ls "$S"/ops/oom/*.oom >/dev/null 2>&1 || ls "$S"/ops/failed/*.failed >/dev/null 2>&1; then
      echo "  ALERT: swk 链未完成但存在失败标记（ops/oom | ops/failed），不自动重挂，需人工处置"
    else
      echo "  swk chain dead (no all_k.done, no failure marks) -> restart chain_swk.sh (idempotent)"
      setsid nohup bash "$S/ops/chain_swk.sh" >/dev/null 2>&1 &
    fi
  fi
  [ -f "$S/ops/all_k.done" ] && echo "  swk chain: all_k.done OK"

  # ---- SR/NQ/XBK 收官队列监护（2026-10-14 追加） ------------------------------
  # 级联 SR -> NQ -> XBK，全部幂等（.done 跳过 + wait 循环），重挂安全；
  # 本链失败标记（SR_*/NQ_*/XB_* 前缀）在案则不重挂，需人工处置。
  # 注意：此块不看全局 ops/oom（历史遗留标记会永久误报警报），只看本链 failed。
  chain_guard () { # $1=tag(SR|NQ|XB) $2=done_marker $3=script $4=log_alias
    local tag=$1 done_m=$2 script=$3 alias=$4
    if [ ! -f "$done_m" ]; then
      if ! pgrep -f "^bash .*ops/${script}$" >/dev/null; then
        if ls "$S"/ops/failed/ 2>/dev/null | grep -q "^${tag}_"; then
          echo "  ALERT: ${alias} 链未完成但有失败标记（ops/failed/${tag}_*），不自动重挂，需人工处置"
        else
          echo "  ${alias} chain dead (no $(basename "$done_m"), no failure marks) -> restart ${script} (idempotent)"
          setsid nohup bash "$S/ops/${script}" >/dev/null 2>&1 &
        fi
      fi
      echo "  ${alias} chain: running/waiting (no $(basename "$done_m") yet)"
    else
      echo "  ${alias} chain: $(basename "$done_m") OK"
    fi
  }
  chain_guard SR "$S/ops/SR_k3_refresh.done"  "run_snp_repair_queue.sh" "SR(SNP补臂)"
  chain_guard NQ "$S/ops/NQ_k3_refresh.done"  "run_nq_queue.sh"        "NQ(cutmix叠加)"
  chain_guard XB "$S/ops/XBK_final.done"      "run_xbk_queue.sh"       "XBK(公式+跨骨干)"
} >> "$ST" 2>&1
