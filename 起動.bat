@echo off
chcp 65001 >nul
cd /d %~dp0
python -c "import sounddevice, numpy" 2>nul
if errorlevel 1 (
  echo 初回セットアップ中... ライブラリを入れるよ
  pip install sounddevice numpy
)
python bakuon.py
pause
