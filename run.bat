@echo off
rem llamaServe - desktop window. Use "run.bat --browser" for the browser or "--headless" for server only.
cd /d "%~dp0"
uv run python -m app %*
