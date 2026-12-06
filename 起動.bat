@echo off
chcp 65001 >nul
cd /d %~dp0
python -c "import sounddevice, numpy, scipy" 2>nul
if errorlevel 1 (
  pip install sounddevice numpy scipy
)
python bakuon.py
pause
