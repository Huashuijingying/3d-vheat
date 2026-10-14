# ============================================================================
# tests/ops/test_swk_chain.sh — SWK 总装链 + watchdog SWK 监护块 沙箱测试
#
# （命名注意：文件名刻意避开 "chain_swk.sh" 子串——watchdog 用
#   pgrep -f "[c]hain_swk\.sh" 判活，测试进程 cmdline 撞上会让 T8 行为测试失真。）
#
# 覆盖（全程沙箱 /tmp，不碰 GPU、不碰真实子链与真实 ops/ 运行态）：
#   T1 chain_swk 成功链路: S->W->K 顺序执行、rc=0、锁清理、总日志落盘
#   T2 && 语义: S 失败 -> W/K 不执行、rc 透传、失败标记 chain_swk_s.failed 写入
#   T3 && 语义: W 失败 -> K 不执行、chain_swk_w.failed 写入、s 的标记不误写
#   T4 互斥幂等: 存活实例持锁 -> 第二实例直接退出且不执行子链
#   T5 防孤儿: 同名子链孤儿在跑 -> chain_swk 等待而非双跑（enter/exit 不重叠）
#   T6 bash -n 语法检查（真实 ops/chain_swk.sh / ops/watchdog.sh）
#   T7 watchdog 新块结构断言（真实文件）
#   T8 watchdog 行为(沙箱): 死链->重挂; all_k.done->不动; 存活->不重挂; ALERT->不重挂
#      （真实 chain_swk 实例存活时自动 SKIP——沙箱 pgrep 会误匹配真实实例）
#
# 子链桩: 记录 "<phase> enter|exit <pid> <ts>" 到沙箱根 calls.log；
#         .fail_<p> 注入失败码、.sleep_<p> 注入耗时(s)，据此断言顺序/中止/无重叠。
#
# 用法: cd /srv/3dvheat-ext && bash tests/ops/test_swk_chain.sh    (退出码 0=全绿)
# ============================================================================
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
CHAIN=$REPO/ops/chain_swk.sh
WATCHDOG=$REPO/ops/watchdog.sh
FAIL=0
SB=""
SB2=""

pass() { echo "PASS: $*"; }
fail() { echo "FAIL: $*"; FAIL=1; }
skip() { echo "SKIP: $*"; }

cleanup() {
  [ -n "$SB2" ] && [ -d "$SB2" ] && rm -rf "$SB2"
  [ -n "$SB" ] && [ -d "$SB" ] && rm -rf "$SB"
}
trap cleanup EXIT

# ---- 沙箱工具 ---------------------------------------------------------------
make_stub() { # $1=沙箱根 $2=phase
  cat > "$1/ops/chain_${2}_phase.sh" <<EOF
#!/usr/bin/env bash
echo "${2} enter \$\$ \$(date +%s)" >> calls.log
sleep "\$(cat .sleep_${2} 2>/dev/null || echo 0)"
code=0
[ -f ".fail_${2}" ] && code=\$(cat ".fail_${2}")
echo "${2} exit \$(date +%s)" >> calls.log
exit "\$code"
EOF
  chmod +x "$1/ops/chain_${2}_phase.sh"
}

make_chain_sandbox() { # $1=沙箱根
  mkdir -p "$1/ops/logs" "$1/ops/failed" "$1/data"
  make_stub "$1" s; make_stub "$1" w; make_stub "$1" k
  cp "$CHAIN" "$1/ops/chain_swk.sh"
}

check_no_overlap() { # $1=calls.log $2=描述（enter/exit 严格交替 = 无并发双跑）
  if awk '
    $2=="enter" { if (open[$1]++) { print "  OVERLAP:", $0; bad=1 } next }
    $2=="exit"  { if (!open[$1]) { print "  EXIT_NO_ENTER:", $0; bad=1 } else open[$1]=0; next }
    { print "  BADLINE:", $0; bad=1 }
    END { exit bad?1:0 }' "$1"; then
    pass "$2: enter/exit 无重叠"
  else
    fail "$2: enter/exit 重叠或格式错"
  fi
}

enter_order() { # $1=calls.log -> 输出 enter 顺序（如 "s w k "）
  awk '$2=="enter"{printf "%s ", $1} END{print ""}' "$1"
}

run_chain() { # $1=沙箱根（在无关 cwd 下跑，验证脚本自带 cd）
  ( cd / && bash "$1/ops/chain_swk.sh" )
}

echo "== T1 成功链路 =="
SB2=$(mktemp -d /tmp/swk_chain_t1.XXXXXX)
make_chain_sandbox "$SB2"
run_chain "$SB2"; rc=$?
[ "$rc" -eq 0 ] && pass "T1 rc=0" || fail "T1 rc=$rc（期望 0）"
if [ "$(enter_order "$SB2/calls.log" 2>/dev/null)" = "s w k " ]; then
  pass "T1 顺序 s->w->k"
else
  fail "T1 顺序: $(enter_order "$SB2/calls.log" 2>/dev/null || echo '(无 calls.log)')"
fi
check_no_overlap "$SB2/calls.log" "T1"
[ ! -f "$SB2/ops/chain_swk.lock" ] && pass "T1 退出后锁已清理" || fail "T1 锁残留"
grep -q "SWK 总装链启动" "$SB2/ops/logs/chain_swk.log" && pass "T1 总日志落盘" || fail "T1 总日志缺失"
grep -q "SWK 总装链全部完成" "$SB2/ops/logs/chain_swk.log" && pass "T1 完成行" || fail "T1 缺完成行"
rm -rf "$SB2"; SB2=""

echo "== T2 && 语义: S 失败 =="
SB2=$(mktemp -d /tmp/swk_chain_t2.XXXXXX)
make_chain_sandbox "$SB2"
echo 5 > "$SB2/.fail_s"
run_chain "$SB2"; rc=$?
[ "$rc" -eq 5 ] && pass "T2 rc 透传=5" || fail "T2 rc=$rc（期望 5）"
[ "$(enter_order "$SB2/calls.log" 2>/dev/null)" = "s " ] && pass "T2 仅 S 执行(W/K 未跑)" || fail "T2 顺序: $(enter_order "$SB2/calls.log" 2>/dev/null || echo '?')"
[ -f "$SB2/ops/failed/chain_swk_s.failed" ] && pass "T2 失败标记 chain_swk_s.failed" || fail "T2 缺 chain_swk_s.failed"
grep -q "ALERT" "$SB2/ops/logs/chain_swk.log" && pass "T2 ALERT 日志" || fail "T2 缺 ALERT 日志"
rm -rf "$SB2"; SB2=""

echo "== T3 && 语义: W 失败 =="
SB2=$(mktemp -d /tmp/swk_chain_t3.XXXXXX)
make_chain_sandbox "$SB2"
echo 6 > "$SB2/.fail_w"
run_chain "$SB2"; rc=$?
[ "$rc" -eq 6 ] && pass "T3 rc 透传=6" || fail "T3 rc=$rc（期望 6）"
[ "$(enter_order "$SB2/calls.log" 2>/dev/null)" = "s w " ] && pass "T3 仅 S,W 执行(K 未跑)" || fail "T3 顺序: $(enter_order "$SB2/calls.log" 2>/dev/null || echo '?')"
[ -f "$SB2/ops/failed/chain_swk_w.failed" ] && pass "T3 失败标记 chain_swk_w.failed" || fail "T3 缺 chain_swk_w.failed"
[ ! -f "$SB2/ops/failed/chain_swk_s.failed" ] && pass "T3 S 成功未误写标记" || fail "T3 S 标记误写"
rm -rf "$SB2"; SB2=""

echo "== T4 互斥幂等 =="
SB2=$(mktemp -d /tmp/swk_chain_t4.XXXXXX)
make_chain_sandbox "$SB2"
bash -c "echo \$\$ > '$SB2/ops/chain_swk.lock'; exec sleep 25" &
HOLDER=$!
sleep 0.3
run_chain "$SB2"; rc=$?
kill "$HOLDER" 2>/dev/null
wait "$HOLDER" 2>/dev/null || true
[ "$rc" -eq 0 ] && pass "T4 第二实例 rc=0 直接退出" || fail "T4 rc=$rc（期望 0）"
[ ! -f "$SB2/calls.log" ] && pass "T4 第二实例未执行子链" || fail "T4 子链被第二实例执行"
grep -q "另一实例" "$SB2/ops/logs/chain_swk.log" && pass "T4 幂等日志" || fail "T4 缺幂等日志"
rm -rf "$SB2"; SB2=""

echo "== T5 防孤儿双跑 =="
SB2=$(mktemp -d /tmp/swk_chain_t5.XXXXXX)
make_chain_sandbox "$SB2"
echo 2 > "$SB2/.sleep_s"   # 孤儿 S 桩跑 2s
# 模拟孤儿：cwd 须在沙箱内（桩按相对路径写 calls.log/.sleep_s）；
# cmdline 为 bash ops/chain_s_phase.sh，guard 的 pgrep 按 cmdline 匹配
( cd "$SB2" && bash ops/chain_s_phase.sh ) &
ORPHAN=$!
sleep 0.3
SWK_WAIT_INTERVAL=1 bash "$SB2/ops/chain_swk.sh"; rc=$?
wait "$ORPHAN" 2>/dev/null || true
[ "$rc" -eq 0 ] && pass "T5 rc=0（等孤儿结束后接力）" || fail "T5 rc=$rc"
[ "$(enter_order "$SB2/calls.log" 2>/dev/null)" = "s s w k " ] && pass "T5 enter 序 s s w k" || fail "T5 顺序: $(enter_order "$SB2/calls.log" 2>/dev/null || echo '?')"
check_no_overlap "$SB2/calls.log" "T5"
grep -q "已有实例在跑" "$SB2/ops/logs/chain_swk.log" && pass "T5 等待日志" || fail "T5 缺等待日志"
rm -rf "$SB2"; SB2=""

echo "== T6 bash -n 语法 =="
if bash -n "$CHAIN" 2>/dev/null && bash -n "$WATCHDOG" 2>/dev/null; then
  pass "T6 bash -n 通过"
else
  fail "T6 bash -n 失败或文件缺失（$CHAIN / $WATCHDOG）"
fi

echo "== T7 watchdog 新块结构 =="
grep -q 'all_k.done' "$WATCHDOG" && pass "T7 含 all_k.done 判据" || fail "T7 缺 all_k.done 判据"
grep -q '\[c\]hain_swk' "$WATCHDOG" && pass "T7 含 [c]hain_swk pgrep 判活" || fail "T7 缺 [c]hain_swk 判活"
grep -q 'restart chain_swk.sh' "$WATCHDOG" && pass "T7 含 setsid 重挂动作" || fail "T7 缺重挂动作"
grep -q 'ALERT: swk' "$WATCHDOG" && pass "T7 含 ALERT 分支" || fail "T7 缺 ALERT 分支"
grep -q 'chain_swk.lock' "$CHAIN" 2>/dev/null && pass "T7 chain_swk 含互斥锁" || fail "T7 chain_swk 缺互斥锁"
grep -q 'all_r.done' "$CHAIN" 2>/dev/null && pass "T7 chain_swk 注明等待 all_r.done" || fail "T7 chain_swk 缺 all_r.done 说明"

echo "== T8 watchdog 行为（沙箱） =="
# 跳过判据用锚定模式 ^bash ...$（同 watchdog 主链监护的注释）：本测试若经含
# "ops/chain_swk.sh" 字样的 ssh 命令行调用，未锚定的 [c]hain_swk\.sh 会误匹配
# 自身 ssh 包装进程。锚定后只认真实的 chain_swk 实例（bash .../ops/chain_swk.sh）。
REAL_ALIVE=$(pgrep -f "^bash .*ops/chain_swk\.sh$" 2>/dev/null | head -1 || true)
if [ -n "$REAL_ALIVE" ]; then
  skip "T8（真实 chain_swk 实例存活 pid=$REAL_ALIVE，沙箱 pgrep 会误匹配；需在无真实实例时运行）"
else
  t8_prep() { # $1=沙箱根
    mkdir -p "$1/ops/logs" "$1/data"
    touch "$1/data/scanobjectnn_main_split.zip.done" "$1/data/scanobjectnn_h5_files.zip.done" "$1/ops/all_ext.done"
    sed "s|^S=/srv/3dvheat-ext\$|S=$1|" "$WATCHDOG" > "$1/watchdog.sh"
    grep -q "^S=$1\$" "$1/watchdog.sh" || { fail "T8 沙箱 watchdog S 替换失败"; return 1; }
  }
  t8_stub() { # $1=沙箱根 $2=额外sleep秒(0=即退)
    {
      echo '#!/usr/bin/env bash'
      echo 'echo "launched $(date +%s%N)" >> "$(dirname "$0")/../sentinel"'
      [ "${2:-0}" != "0" ] && echo "sleep $2"
      :
    } > "$1/ops/chain_swk.sh"
    chmod +x "$1/ops/chain_swk.sh"
  }
  run_wd() { bash "$1/watchdog.sh" >/dev/null 2>&1 || true; }

  # a) 死链 -> 重挂
  SB=$(mktemp -d /tmp/swk_wd_a.XXXXXX)
  if t8_prep "$SB"; then
    t8_stub "$SB"
    run_wd "$SB"
    for i in $(seq 1 20); do [ -f "$SB/sentinel" ] && break; sleep 0.5; done
    [ -f "$SB/sentinel" ] && pass "T8a 死链被重挂" || fail "T8a 未重挂"
    grep -q "restart chain_swk.sh" "$SB/ops/status.log" && pass "T8a status 记录重挂" || fail "T8a status 缺重挂记录"
  fi
  rm -rf "$SB"; SB=""

  # b) all_k.done 已在 -> 不动
  SB=$(mktemp -d /tmp/swk_wd_b.XXXXXX)
  if t8_prep "$SB"; then
    t8_stub "$SB"
    touch "$SB/ops/all_k.done"
    run_wd "$SB"
    [ ! -f "$SB/sentinel" ] && pass "T8b 已完成不重挂" || fail "T8b 不应重挂"
    grep -q "all_k.done OK" "$SB/ops/status.log" && pass "T8b status 记录完成态" || fail "T8b status 缺完成记录"
  fi
  rm -rf "$SB"; SB=""

  # c) 存活 -> 不重挂（无双实例）
  SB=$(mktemp -d /tmp/swk_wd_c.XXXXXX)
  if t8_prep "$SB"; then
    t8_stub "$SB" 12
    bash "$SB/ops/chain_swk.sh" & ALIVE=$!
    sleep 0.5
    run_wd "$SB"
    sleep 0.3
    kill "$ALIVE" 2>/dev/null
    n=$(wc -l < "$SB/sentinel" 2>/dev/null || echo 0)
    [ "$n" = "1" ] && pass "T8c 存活实例不被二次重挂" || fail "T8c sentinel 行数=$n（期望 1）"
    grep -q "restart chain_swk.sh" "$SB/ops/status.log" && fail "T8c 不应出现重挂记录" || pass "T8c 无重挂记录"
  fi
  rm -rf "$SB"; SB=""

  # d) ALERT（失败标记）-> 不重挂
  SB=$(mktemp -d /tmp/swk_wd_d.XXXXXX)
  if t8_prep "$SB"; then
    t8_stub "$SB"
    mkdir -p "$SB/ops/oom"; touch "$SB/ops/oom/fake_step.oom"
    run_wd "$SB"
    [ ! -f "$SB/sentinel" ] && pass "T8d ALERT 状态不重挂" || fail "T8d ALERT 状态不应重挂"
    grep -q "ALERT: swk 链未完成但存在失败标记" "$SB/ops/status.log" && pass "T8d ALERT 记录" || fail "T8d 缺 ALERT 记录"
  fi
  rm -rf "$SB"; SB=""
fi

echo "== 汇总 =="
if [ "$FAIL" -eq 0 ]; then
  echo "ALL PASS"
  exit 0
else
  echo "HAS FAILURES"
  exit 1
fi
