@echo off
setlocal enabledelayedexpansion
REM Double-click to start MSI-Spa (napari-MSI Spatial Explorer).
REM First time only: double-click INSTALL.bat (creates the conda env "msi-spa").
cd /d "%~dp0"
set "LOG=%~dp0launch.log"
echo Starting MSI-Spa ... (log: launch.log)

REM 1) Environment folder recorded by INSTALL.bat (works with several conda installs)
if exist "%~dp0.msi_spa_env" (
    set /p PREFIX=<"%~dp0.msi_spa_env"
    if exist "!PREFIX!\python.exe" (
        call "!PREFIX!\..\..\Scripts\activate.bat" "!PREFIX!" >> "%LOG%" 2>&1
        goto :run
    )
)

REM 2) conda already on PATH (Anaconda Prompt)?
where conda >nul 2>nul
if %errorlevel%==0 goto :activate

REM 3) common install locations
for %%P in ("%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniforge3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\miniconda3" "C:\Anaconda3" "C:\Miniconda3") do (
    if exist "%%~P\envs\msi-spa\python.exe" (
        call "%%~P\Scripts\activate.bat" "%%~P\envs\msi-spa" >> "%LOG%" 2>&1
        goto :run
    )
)
echo Could not find the MSI-Spa environment. Run INSTALL.bat first.
pause
exit /b 1

:activate
call conda activate msi-spa >> "%LOG%" 2>&1
if errorlevel 1 (
    echo The conda environment "msi-spa" was not found. Run INSTALL.bat first.
    pause
    exit /b 1
)

:run
python launch.py >> "%LOG%" 2>&1
if errorlevel 1 (
    echo MSI-Spa stopped with an error. See launch.log in this folder.
    pause
)
