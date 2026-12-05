#!/bin/bash
# Verify the files, then run every offline test.  No Unity, ROS or GPU needed.
# Usage (inside the container):  bash /root/halo/v2/install.sh
set -u
cd "$(dirname "$0")" || exit 1
echo "== HALO v2: $(pwd) =="
python3 -c 'import sys; v = sys.version_info; print("Python", sys.version.split()[0]); sys.exit(0 if v >= (3, 8) else 1)' \
  || { echo "需要 Python >= 3.8"; exit 1; }
echo "-- 校验文件 --"
if ! sha256sum --quiet -c SHA256SUMS; then
  echo "文件和打包时不一致 (下载不完整或被改过), 重新解压一次"; exit 1
fi
echo "全部 $(wc -l < SHA256SUMS) 个文件一致"
mkdir -p /root/halo/v2_results
LOG=/root/halo/v2_results/offline_tests.log
: > "$LOG"
fail=0
for t in test_core.py test_instruct.py test_llm_instruct.py test_patch.py test_frontends.py test_encoder.py test_analyze.py test_prompt_free.py test_ros.py; do
  printf -- "-- %-18s " "$t"
  start=$(date +%s)
  if python3 "$t" >> "$LOG" 2>&1; then
    echo "通过  ($(( $(date +%s) - start )) s)"
  else
    echo "失败  -- 看 $LOG"; fail=$((fail + 1))
  fi
done
grep -c "\[PASS\]" "$LOG" | xargs echo "检查项通过:"
if [ "$fail" -ne 0 ]; then
  echo; grep "\[FAIL\]\|Error\|Traceback" "$LOG" | head -20
  echo "== $fail 个测试文件失败: 把 $LOG 发给 Claude =="; exit 1
fi
echo "== 离线测试全部通过. 下一步: 启动仿真, 跑 selfcheck.py =="
