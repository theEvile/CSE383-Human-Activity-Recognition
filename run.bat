@echo off
setlocal
cd /d "%~dp0"
echo === CSE383 HAR pipeline ===

if not exist ".venv\Scripts\python.exe" (
    echo [FAIL] Environment missing. Run setup.bat first.
    exit /b 1
)
set "PY=.venv\Scripts\python.exe"

if not exist "data\raw\UCI HAR Dataset\features.txt" (
    echo [FAIL] Dataset not found. Extract the official UCI ZIP so that this exists:
    echo        data\raw\UCI HAR Dataset\features.txt
    exit /b 1
)

echo --- Step 1/3: dataset validation ---
%PY% -m src.validation
if errorlevel 1 (
    echo [FAIL] Dataset validation failed. Status: HOLD
    exit /b 1
)

echo --- Step 2/3: training, evaluation, reports ---
%PY% -m src.train
if errorlevel 1 (
    echo [FAIL] Pipeline failed. Status: HOLD
    exit /b 1
)

echo --- Step 3/3: tests ---
%PY% -m pytest -q
if errorlevel 1 (
    echo [FAIL] Tests failed. Status: HOLD
    exit /b 1
)

echo [PASS] All steps succeeded. See outputs\, reports\final_report.md and reports\figures\
exit /b 0
