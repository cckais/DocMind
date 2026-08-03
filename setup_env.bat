@echo off
chcp 65001 >nul
REM ============================================================
REM  DocMind project env setup (cmd.exe compatible)
REM ============================================================
REM  Purpose: redirect HF model cache to project hub\ folder
REM  Usage  : setup_env.bat
REM  Effect : env vars valid for this cmd session only
REM ============================================================

REM 1) Locate script directory
cd /d "%~dp0"

REM ============================================================
REM Set HF_HOME to the PROJECT ROOT. HuggingFace looks for
REM models under HF_HOME/hub/, so with project root, models
REM will be at <project>\hub\models--*.
REM
REM (Earlier we used `subst Q:` to dodge the SPACE in the
REM  project path; that turned out to be unnecessary - the
REM  real issue was that HF_HOME was pointing to the hub
REM  folder itself, not its parent.)
REM ============================================================
set "HF_HOME=%cd%"

REM 2) Other env vars (current session only)
set "HF_ENDPOINT=https://hf-mirror.com"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

REM ============================================================
REM 3) PYTHONPATH: 让 chainlit / python 能找到 core.* 模块
REM    项目重组后, 入口脚本在 app/ 与 scripts/ 子目录,
REM    核心库在 core/, 需要把项目根加进 sys.path。
REM ============================================================
set "PYTHONPATH=%cd%;%PYTHONPATH%"

REM ============================================================
REM Offline mode toggle:
REM   HF_HUB_OFFLINE=1 -> force use local cache (no network)
REM   HF_HUB_OFFLINE=0 -> allow network download
REM
REM When models already exist in %HF_HOME%\hub\, keep this at 1
REM to avoid "can't connect to hf-mirror.com" errors caused by
REM unstable mirror DNS. Set to 0 only when you need to download
REM a NEW model that is not yet cached.
REM ============================================================
if "%HF_HUB_OFFLINE%"=="" set "HF_HUB_OFFLINE=1"

REM 3) Create hub dir if missing
if not exist "%HF_HOME%\hub" (
    mkdir "%HF_HOME%\hub"
    echo [env] Created cache dir: %HF_HOME%\hub
)

REM 4) Echo confirmation
echo.
echo ============================================================
echo   DocMind env loaded (cmd.exe)
echo ============================================================
echo   HF_HOME         = %HF_HOME%
echo   HF_ENDPOINT     = %HF_ENDPOINT%
echo   HF_HUB_OFFLINE  = %HF_HUB_OFFLINE%   (1=offline, 0=online)
echo   HF_HUB_DISABLE_SYMLINKS_WARNING = %HF_HUB_DISABLE_SYMLINKS_WARNING%
echo   PYTHONPATH       = %PYTHONPATH%
echo   (Hub models will be searched under: %HF_HOME%\hub\)
echo ============================================================
echo.
echo Now you can run:
echo   chainlit run app\main.py -w
echo   python -m scripts.evaluate_retriever your_doc.pdf
echo.
echo Tip: env vars are lost when this cmd window closes.
echo      Permanent setup (admin cmd):
echo        setx HF_HOME "%HF_HOME%"
echo        setx HF_ENDPOINT "https://hf-mirror.com"
echo        setx HF_HUB_OFFLINE "1"
echo.
echo To download a NEW model temporarily allow network:
echo        set HF_HUB_OFFLINE=0
echo.