#!/usr/bin/env bash
# 去关联门禁：扫描仓库是否残留 AlphaRadar / 股票域 / 失效模块引用 痕迹。
# 全部通过 → exit 0；任一命中 → 打印命中行并 exit 1（可用于 CI / pre-commit）。
#
# 用法：
#   bash scripts/check_no_alpharadar.sh      # 在仓库任意位置跑
#   ./scripts/check_no_alpharadar.sh         # 已 chmod +x
#
# 只扫 **git 跟踪的文件**（用 git grep）：因此 .gitignore 的本地密钥
# （config/*.keys.yaml）、运行时数据（chat_sessions/ memory_bank/ .cache/）、
# __pycache__ 都不计入——门禁判定的是「随仓库发布出去的内容」，不是本地私货。
# 白名单：README.md 里保留的一句「出处」（脱胎自 AlphaRadar）允许出现 alpharadar；
#         本脚本自身排除（否则脚本里写的 pattern 会自己命中自己）。
set -uo pipefail

cd "$(dirname "$0")/.." || exit 2

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "✗ 不在 git 仓库内，无法用 git grep 限定到跟踪文件。" >&2
  exit 2
fi

SELF='scripts/check_no_alpharadar.sh'
fail=0

run_gate() {
  local name="$1" pattern="$2" whitelist="${3:-}"
  local hits
  hits=$(git grep -niE "$pattern" -- . ":(exclude)${SELF}" 2>/dev/null || true)
  if [ -n "$whitelist" ]; then
    hits=$(printf '%s\n' "$hits" | grep -vE "$whitelist" || true)
  fi
  hits=$(printf '%s\n' "$hits" | grep -v '^$' || true)
  if [ -n "$hits" ]; then
    echo "✗ $name —— 命中："
    printf '%s\n' "$hits" | sed 's/^/    /'
    fail=1
  else
    echo "✓ $name"
  fi
}

echo "== agent-core 去关联门禁（仅扫 git 跟踪文件）=="

# 1) 字面 AlphaRadar：仅允许 README.md 的一句出处
run_gate "GATE1 alpharadar 字面（仅 README 出处放行）" 'alpharadar' '^README\.md:'

# 2) 股票/业务域措辞
run_gate "GATE2 域措辞（盘前/盘中/股票/copilot/webui/tushare…）" \
  '盘中|盘前|copilot|股票|个股|A股|资金流|板块|持仓|涨停|龙虎|东方财富|条件单|做T|ts_code|飞书|premarket|StockAgent|tushare|\bwebui\b'

# 3) 指向已不存在的旧模块的引用
run_gate "GATE3 失效模块引用（agents.base / orchestrator.intraday …）" \
  'agents\.base|agents/base|orchestrator\.intraday|orchestrator/intraday|output\.memory_store|output/memory_store|shared_prompts|run_morning_call|eval\.judge|orchestrator\.cache|orchestrator\.snapshot'

# 4) 已删除的股票字段
run_gate "GATE4 股票字段（stock_code / sector …）" \
  'stock_code|stock_name|\bsector\b|report_id'

# 5) key 池锁前缀
run_gate "GATE5 锁前缀 alpharadar_key_" \
  'alpharadar_key_'

echo
if [ "$fail" -eq 0 ]; then
  echo "✅ 全部通过：仓库无 AlphaRadar / 股票域 残留。"
else
  echo "❌ 有残留，见上方命中行。"
fi
exit "$fail"
