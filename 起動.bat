@echo off
chcp 65001 >nul
cd /d %~dp0
where py >nul 2>nul
if %errorlevel%==0 (set PY=py) else (set PY=python)
%PY% -c "import sounddevice, numpy, scipy" 2>nul
if errorlevel 1 (
  %PY% -m pip install sounddevice numpy scipy
  %PY% -c "import sounddevice, numpy, scipy" 2>nul
  if errorlevel 1 (
    echo ライブラリが入らなかった。pythonが入ってるか確認して
    pause
    exit /b 1
  )
)
%PY% bakuon.py
pause
