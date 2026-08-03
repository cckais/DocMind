<#
.SYNOPSIS
    为 DocMind 项目固化 HuggingFace 缓存路径与国内镜像源, 避免重复下载模型。

.DESCRIPTION
    设置以下环境变量 (仅当前 PowerShell 会话生效):
      - HF_HOME         : 模型缓存根目录, 指向项目内的 hub\ 文件夹
      - HF_ENDPOINT     : 国内镜像源 hf-mirror.com, 加速下载
      - HF_HUB_DISABLE_SYMLINKS_WARNING : 关闭 Windows symlink 警告

    用法 (在项目根目录执行):
      PS>  . .\setup_env.ps1
      PS>  python evaluate_retriever.py 公司休假管理制度.pdf

    关闭会话即失效; 如需永久生效, 见脚本末尾的"永久设置"说明。

.NOTES
    Author : DocMind
    Created: 2026-07-29
#>

# ============================================================
# 1) 定位项目根目录 (本脚本所在目录)
# ============================================================
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = $ScriptDir
$HubDir = Join-Path $ProjectRoot "hub"

# ============================================================
# 2) 创建 hub 目录 (不存在时)
# ============================================================
if (-not (Test-Path $HubDir)) {
    New-Item -ItemType Directory -Path $HubDir -Force | Out-Null
    Write-Host "[env] 已创建缓存目录: $HubDir" -ForegroundColor Yellow
}

# ============================================================
# 3) 设置环境变量 (覆盖任何已存在的值)
# ============================================================
$env:HF_HOME = $HubDir
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
if (-not $env:HF_HUB_OFFLINE) { $env:HF_HUB_OFFLINE = "1" }

# ============================================================
# 3.5) PYTHONPATH: 让 chainlit / python 能找到 core.* 模块
#      项目重组后, 入口脚本在 app/ 与 scripts/ 子目录,
#      核心库在 core/, 需要把项目根加进 sys.path。
# ============================================================
$env:PYTHONPATH = "$ProjectRoot;$env:PYTHONPATH"

# ============================================================
# 4) 回显确认
# ============================================================
Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  DocMind 环境变量已加载" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  HF_HOME         = $env:HF_HOME" -ForegroundColor Green
Write-Host "  HF_ENDPOINT     = $env:HF_ENDPOINT" -ForegroundColor Green
Write-Host "  HF_HUB_OFFLINE  = $env:HF_HUB_OFFLINE   (1=offline, 0=online)" -ForegroundColor Green
Write-Host "  HF_HUB_DISABLE_SYMLINKS_WARNING = $env:HF_HUB_DISABLE_SYMLINKS_WARNING" -ForegroundColor Green
Write-Host "  PYTHONPATH       = $env:PYTHONPATH" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "现在可以运行:" -ForegroundColor Yellow
Write-Host "  chainlit run app\main.py -w                      # 启动 Chainlit Web UI" -ForegroundColor White
Write-Host "  python -m scripts.evaluate_retriever <文档.pdf>  # 运行检索评估" -ForegroundColor White
Write-Host ""
Write-Host "提示: 关掉此 PowerShell 窗口后, 环境变量会失效。" -ForegroundColor Gray
Write-Host "      永久设置: setx HF_HOME `"$HubDir`"" -ForegroundColor Gray
Write-Host "               setx HF_ENDPOINT `"https://hf-mirror.com`"" -ForegroundColor Gray
Write-Host ""
