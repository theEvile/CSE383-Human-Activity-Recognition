@echo off
setlocal
cd /d "%~dp0"
echo === CSE383 HAR setup ===

where python >nul 2>&1
if errorlevel 1 (
    echo [FAIL] Python not found on PATH. Install Python 3.11 or newer.
    exit /b 1
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
    echo [FAIL] Python 3.11 or newer is required.
    exit /b 1
)

python -c "import sys; print('Using Python', sys.version.split()[0])"
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [FAIL] Could not create .venv
        exit /b 1
    )
)

echo Installing pinned dependencies ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [FAIL] Dependency installation failed. Supported Python: 3.11 to 3.13, 64-bit.
    echo        If .venv was built with another Python, delete the .venv folder and rerun setup.bat.
    exit /b 1
)

echo Verifying installation ...
".venv\Scripts\python.exe" -c "import numpy, pandas, sklearn, matplotlib, joblib, pytest; print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| scikit-learn', sklearn.__version__)"
if errorlevel 1 (
    echo [FAIL] Installation verification failed.
    exit /b 1
)

echo [SUCCESS] Setup complete. Next: extract "UCI HAR Dataset" into data\raw\ and run run.bat
exit /b 0
