@echo off
cd /d "%~dp0"
set VIRTUAL_ENV=
uv sync --python 3.12 --locked --extra evaluation
pause
