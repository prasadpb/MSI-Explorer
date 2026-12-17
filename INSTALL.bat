@echo off
setlocal enabledelayedexpansion
REM One-click installer for MSI-Spa (Windows). Double-click this file.
REM Creates/updates the conda env "msi-spa" from environment.yml,
REM installs Miniforge first if no conda is found, runs a self-check and
REM puts a shortcut on the Desktop. Everything is logged to install.log.
cd /d "%~dp0"
set "LOG=%~dp0install.log"
echo MSI-Spa install started %DATE% %TIME% > "%LOG%"
echo.
echo  MSI-Spa installer - this can take 10-20 minutes the first time.
echo  Details are written to: %LOG%
echo.

set "CONDA_ACT="
for %%P in ("%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniforge3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3" "%ProgramData%\miniforge3") do (
    if not defined CONDA_ACT if exist "%%~P\Scripts\activate.bat" set "CONDA_ACT=%%~P"
)
where conda >nul 2>nul
if %errorlevel%==0 (
    echo Found conda on PATH. >> "%LOG%"
) else if defined CONDA_ACT (
    echo Found conda in !CONDA_ACT! >> "%LOG%"
    call "!CONDA_ACT!\Scripts\activate.bat" "!CONDA_ACT!"
) else (
    echo No conda found. Installing Miniforge for the current user only...
    echo No conda found; downloading Miniforge >> "%LOG%"
    set "MF=%TEMP%\Miniforge3-Windows-x86_64.exe"
    curl -L -o "!MF!" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe >> "%LOG%" 2>&1
    if errorlevel 1 goto :fail_download
    start /wait "" "!MF!" /InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /S /D=%USERPROFILE%\miniforge3
    if not exist "%USERPROFILE%\miniforge3\Scripts\activate.bat" goto :fail_download
    set "CONDA_ACT=%USERPROFILE%\miniforge3"
    call "!CONDA_ACT!\Scripts\activate.bat" "!CONDA_ACT!"
)

for /f "delims=" %%B in ('conda info --base') do set "CBASE=%%B"
if not defined CBASE goto :fail_env
set "PREFIX=!CBASE!\envs\msi-spa"
echo Conda base: !CBASE! >> "%LOG%"
echo Environment folder: !PREFIX! >> "%LOG%"
echo Creating/updating the environment "msi-spa" in !PREFIX! ...
if exist "!PREFIX!\python.exe" (
    call conda env update -p "!PREFIX!" -f environment.yml --prune >> "%LOG%" 2>&1
) else (
    call conda env create -p "!PREFIX!" -f environment.yml >> "%LOG%" 2>&1
)
if errorlevel 1 goto :fail_env

REM Remember the exact environment so the launcher never has to guess
> "%~dp0.msi_spa_env" echo !PREFIX!
call "!CBASE!\Scripts\activate.bat" "!PREFIX!"

echo Installing napari + Qt (PyQt6) and MSI-Spa with pip - this is the slow part ...
python -m pip install --upgrade pip >> "%LOG%" 2>&1
python -m pip install "napari[pyqt6]" >> "%LOG%" 2>&1
if errorlevel 1 goto :fail_env
python -m pip install -e . >> "%LOG%" 2>&1
if errorlevel 1 goto :fail_env
echo.
echo Running self-check ...
python -m msi_spa._cli --check
if errorlevel 1 goto :fail_check

REM Desktop shortcut to the launcher
powershell -NoProfile -Command "$s=(New-Object -COM WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\MSI-Spa.lnk'); $s.TargetPath='%~dp0launch_msi_spa.bat'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%~dp0src\msi_spa\ressources\logo.ico'; $s.Save()" >> "%LOG%" 2>&1
echo.
echo  Done. Start MSI-Spa with the "MSI-Spa" shortcut on your Desktop
echo  (or double-click launch_msi_spa.bat in this folder).
echo  Quick start: docs\QUICKSTART.md
pause
exit /b 0

:fail_download
echo.
echo  Could not download/install Miniforge (see install.log).
echo  Install Miniforge or Anaconda manually, then run this file again.
echo  See docs\TROUBLESHOOTING.md
pause
exit /b 1
:fail_env
echo.
echo  The environment could not be created (see install.log, last lines).
echo  Common causes: no internet/proxy, disk space. See docs\TROUBLESHOOTING.md
pause
exit /b 1
:fail_check
echo.
echo  Installed, but the self-check reported problems (see above).
echo  See docs\TROUBLESHOOTING.md and send install.log with your report.
pause
exit /b 1
