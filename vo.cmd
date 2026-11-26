@echo off
rem Starts VO (VI0OS) with its shell, from this folder. Double-click it, or run it in a terminal.
cd /d "%~dp0"
if not exist target\release\vi0os.exe (
    echo VO is not built yet. In this folder, run:  cargo build --release
    pause
    exit /b 1
)
target\release\vi0os.exe %*
