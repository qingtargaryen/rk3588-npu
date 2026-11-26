#!/usr/bin/env bash
# 用 Windows 侧 Chrome/Edge 把 Markdown 打成 PDF。
# 依赖：python3 + markdown（pip install --user markdown）
# 用法：./scripts/md2pdf.sh docs/xxx.md [out.pdf]

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <input.md> [output.pdf]" >&2
    exit 1
fi

SRC=$(readlink -f "$1")
BASE=$(basename "$SRC" .md)
OUT=${2:-"$(dirname "$SRC")/$BASE.pdf"}

WIN_USER=$(cmd.exe /c "echo %USERNAME%" 2>/dev/null | tr -d '\r')
if [ -z "$WIN_USER" ]; then
    echo "无法调用 cmd.exe，确认在 WSL 下运行" >&2
    exit 1
fi

TMP_WIN="C:\\Users\\$WIN_USER\\AppData\\Local\\Temp\\md2pdf"
TMP_WSL="/mnt/c/Users/$WIN_USER/AppData/Local/Temp/md2pdf"
TMP_URL="file:///C:/Users/$WIN_USER/AppData/Local/Temp/md2pdf"
mkdir -p "$TMP_WSL"

python3 - "$SRC" "$TMP_WSL/$BASE.html" "$BASE" <<'PY'
import sys
import markdown

src, dst, title = sys.argv[1], sys.argv[2], sys.argv[3]
body = markdown.markdown(
    open(src, encoding="utf-8").read(),
    extensions=["extra", "tables", "fenced_code", "sane_lists"],
)
html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{title}</title>
<style>
@page {{ size: A4; margin: 18mm 16mm; }}
body {{ font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
        font-size: 11.5pt; line-height: 1.75; color: #222; }}
h1 {{ font-size: 19pt; margin: 0 0 12pt; }}
h2 {{ font-size: 14pt; margin: 18pt 0 8pt; border-bottom: 1px solid #ddd; padding-bottom: 3pt; }}
h3 {{ font-size: 12pt; margin: 14pt 0 6pt; }}
p {{ margin: 0 0 9pt; text-align: justify; }}
ul {{ margin: 0 0 10pt 18pt; padding: 0; }}
li {{ margin: 3pt 0; }}
code {{ font-family: Consolas, monospace; font-size: 10pt; background: #f3f3f3; padding: 1px 3px; }}
</style></head><body>
{body}
</body></html>"""
open(dst, "w", encoding="utf-8").write(html)
PY

CHROME="/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"
EDGE="/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
if [ -x "$CHROME" ]; then
    BROWSER="$CHROME"
elif [ -x "$EDGE" ]; then
    BROWSER="$EDGE"
else
    echo "没找到 Windows 侧 Chrome 或 Edge" >&2
    exit 1
fi

"$BROWSER" --headless=new --disable-gpu --no-sandbox --no-pdf-header-footer \
    --print-to-pdf="$TMP_WIN\\$BASE.pdf" "$TMP_URL/$BASE.html" >/dev/null 2>&1

cp "$TMP_WSL/$BASE.pdf" "$OUT"
echo "PDF: $OUT"
