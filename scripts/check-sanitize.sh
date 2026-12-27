#!/usr/bin/env bash
# 提交前脱敏扫描守卫：拦截任何本机路径、用户名、邮箱或凭据泄漏。
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PATTERNS=(
  '/Users/[A-Za-z0-9._-]+'
  '/home/[A-Za-z0-9._-]+'
  '/private/tmp/'
  'C:\\Users\\'
  'ghp_[A-Za-z0-9]{20,}'
  'gho_[A-Za-z0-9]{20,}'
  'sk-[A-Za-z0-9]{20,}'
  'AIza[0-9A-Za-z_-]{35}'
  'BEGIN (RSA|OPENSSH|EC) PRIVATE KEY'
  '[A-Za-z0-9._%+-]+@(gmail|qq|163|foxmail)\.com'
)

FAILED=0
for pat in "${PATTERNS[@]}"; do
  # 排除自身检测脚本与 .git 目录
  if grep -rnE --exclude-dir=.git --exclude="check-sanitize.sh" "$pat" .; then
    echo "[SANITIZE FAIL] matched forbidden pattern: $pat"
    FAILED=1
  fi
done

if [ "$FAILED" -ne 0 ]; then
  echo "Sanitization check FAILED. Remove sensitive strings before committing."
  exit 1
fi

echo "[SANITIZE OK] No local paths, personal emails, or secrets detected."
