@echo off
rem Day 001: double-click to open the traffic city. Pass "analyze" or "bench" for the other scripts.
cd /d "%~dp0"
where py >nul 2>nul || (echo Python is not installed: get it from python.org & pause & exit /b 1)
if /i "%1"=="analyze" (
    py -m pip install -q -r requirements.txt && py analyze.py
) else if /i "%1"=="bench" (
    py benchmark.py && py rush_hour.py && py -m pip install -q -r requirements.txt && py draw_search.py
    echo Results written to results\
) else if /i "%1"=="test" (
    py -m unittest discover -s tests -v
) else (
    py main.py
)
if errorlevel 1 pause
