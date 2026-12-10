@echo off
REM Double-click to start napari with MSI-Explorer (env: msi-explorer).
REM First time: double-click INSTALL.bat (creates the env).
cd /d "%~dp0"

where conda >nul 2>nul
if %errorlevel%==0 (
    call conda activate msi-explorer
) else (
    for %%P in ("%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniforge3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3") do (
        if exist "%%~P\Scripts\activate.bat" (
            call "%%~P\Scripts\activate.bat" "%%~P"
            call conda activate msi-explorer
            goto :run
        )
    )
    echo Could not find conda. Run INSTALL.bat first (or open an Anaconda Prompt and run: python launch.py).
    pause
    exit /b 1
)

:run
python launch.py
if errorlevel 1 pause
