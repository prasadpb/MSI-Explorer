@echo off
REM Double-click to start MSI-Spa (napari-MSI Spatial Explorer).
REM First time only: double-click INSTALL.bat (creates the conda env "msi-spa").
cd /d "%~dp0"
set "LOG=%~dp0launch.log"
echo Starting MSI-Spa ... (log: launch.log)

REM 1) conda already on PATH (Anaconda Prompt)?
where conda >nul 2>nul
if %errorlevel%==0 goto :activate

REM 2) common install locations
for %%P in ("%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniforge3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\miniconda3" "C:\Anaconda3" "C:\Miniconda3") do (
    if exist "%%~P\Scripts\activate.bat" (
        call "%%~P\Scripts\activate.bat" "%%~P"
        goto :activate
    )
)
echo Could not find conda. Run INSTALL.bat first.
pause
exit /b 1

:activate
call conda activate msi-spa >> "%LOG%" 2>&1
if errorlevel 1 (
    echo The conda environment "msi-spa" was not found. Run INSTALL.bat first,
    echo or in an Anaconda Prompt: conda env create -f environment.yml
    pause
    exit /b 1
)
python launch.py >> "%LOG%" 2>&1
if errorlevel 1 (
    echo MSI-Spa stopped with an error. See launch.log in this folder.
    pause
)
