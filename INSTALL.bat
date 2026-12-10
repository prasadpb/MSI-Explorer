@echo off
setlocal enabledelayedexpansion
REM One-click installer for MSI-Explorer (Windows). Double-click this file.
REM Creates/updates the conda env "msi-explorer" from environment.yml,
REM installs Miniforge first if no conda is found, runs a self-check and
REM puts a shortcut on the Desktop. Everything is logged to install.log.
cd /d "%~dp0"
set "LOG=%~dp0install.log"
echo MSI-Explorer install started %DATE% %TIME% > "%LOG%"
echo.
echo  MSI-Explorer installer - this can take 10-20 minutes the first time.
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

echo Creating/updating the environment "msi-explorer" ...
call conda env list | findstr /b /c:"msi-explorer " >nul
if %errorlevel%==0 (
    call conda env update -n msi-explorer -f environment.yml --prune >> "%LOG%" 2>&1
) else (
    call conda env create -f environment.yml >> "%LOG%" 2>&1
)
if errorlevel 1 goto :fail_env

call conda activate msi-explorer
echo.
echo Running self-check ...
python -m msi_explorer._cli --check
if errorlevel 1 goto :fail_check

REM Desktop shortcut to the launcher
powershell -NoProfile -Command "$s=(New-Object -COM WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\MSI-Explorer.lnk'); $s.TargetPath='%~dp0launch_msi_explorer.bat'; $s.WorkingDirectory='%~dp0'; $s.Save()" >> "%LOG%" 2>&1
echo.
echo  Done. Start MSI-Explorer with the "MSI-Explorer" shortcut on your Desktop
echo  (or double-click launch_msi_explorer.bat in this folder).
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
