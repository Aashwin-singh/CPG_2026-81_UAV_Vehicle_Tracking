@echo off
REM Final-evaluation demo menu. Double-click it, or run it from cmd.exe.
REM Every step is one key press, so nobody types a long command in front of
REM the panel. The talking points for each step are in demo_package\DEMO_SCRIPT.md.
setlocal
cd /d "%~dp0\.."

REM Use the jmdst environment's Python directly, so no "conda activate" is needed.
set "PY=%USERPROFILE%\miniconda3\envs\jmdst\python.exe"
if not exist "%PY%" set "PY=python"

set "CLIP_U=demo_package\clips\uavdt_M0101.mp4"
set "CLIP_V=demo_package\clips\visdrone_uav0000306.mp4"
set "PRE=demo_package\prerendered"

:menu
cls
echo ============================================================
echo   UAV multi-vehicle tracking - final demonstration
echo ============================================================
echo.
echo   Before the panel arrives
echo     0. Preflight check (must say READY)
echo.
echo   The demonstration
echo     1. Automated tests                      (about 20 s)
echo     2. Link emulator calibration            (about 20 s)
echo     3. Tracker view, UAVDT clip             (13 s of video)
echo     4. Tracker view, VisDrone clip          (14 s of video)
echo     5. Base vs ours, side by side           (13 s of video)
echo     6. Deployment comparison, all four runs (about 80 s)
echo     7. Deployment: packet loss pair only    (about 45 s)
echo     8. Deployment: delay pair only          (about 45 s)
echo.
echo   If something fails live
echo     F. Play the pre-rendered videos and show the saved table
echo.
echo   Maintenance
echo     R. Re-render the fallback videos (quiet machine, about 2 min)
echo     Q. Quit
echo.
echo   Keys in a video window: space pause, n next frame, s slow, q close
echo.
choice /c 012345678FRQ /n /m "Choose: "
set "PICK=%errorlevel%"
echo.
if "%PICK%"=="1"  goto preflight
if "%PICK%"=="2"  goto tests
if "%PICK%"=="3"  goto calibrate
if "%PICK%"=="4"  goto view_u
if "%PICK%"=="5"  goto view_v
if "%PICK%"=="6"  goto compare
if "%PICK%"=="7"  goto deploy_all
if "%PICK%"=="8"  goto deploy_fec
if "%PICK%"=="9"  goto deploy_async
if "%PICK%"=="10" goto fallback
if "%PICK%"=="11" goto rerender
if "%PICK%"=="12" goto end
goto menu

:preflight
"%PY%" scripts\preflight.py --source "%CLIP_U%"
goto back

:tests
"%PY%" -m unittest discover -s tests
goto back

:calibrate
"%PY%" scripts\calibrate_link.py --quick
goto back

:view_u
"%PY%" scripts\demo.py --source "%CLIP_U%" --show
goto back

:view_v
"%PY%" scripts\demo.py --source "%CLIP_V%" --show
goto back

:compare
"%PY%" scripts\demo_compare.py --source "%CLIP_U%" --show
goto back

:deploy_all
"%PY%" scripts\demo_deployment.py
goto back

:deploy_fec
"%PY%" scripts\demo_deployment.py --only fec
goto back

:deploy_async
"%PY%" scripts\demo_deployment.py --only async
goto back

:fallback
if exist "%PRE%\compare_uavdt_M0101.mp4" start "" "%PRE%\compare_uavdt_M0101.mp4"
if exist "%PRE%\uavdt_M0101_tracked.mp4" start "" "%PRE%\uavdt_M0101_tracked.mp4"
if exist "%PRE%\deployment_comparison.txt" type "%PRE%\deployment_comparison.txt"
goto back

:rerender
echo Close Brave, WhatsApp and other apps that use the GPU first: the speed
echo shown in the videos is measured while rendering.
pause
"%PY%" scripts\demo.py --source "%CLIP_U%" --output "%PRE%\uavdt_M0101_tracked.mp4"
"%PY%" scripts\demo.py --source "%CLIP_V%" --output "%PRE%\visdrone_uav0000306_tracked.mp4"
"%PY%" scripts\demo.py --source demo_package\clips\visdrone_uav0000308.mp4 --output "%PRE%\visdrone_uav0000308_tracked.mp4"
"%PY%" scripts\demo_compare.py --source "%CLIP_U%" --output "%PRE%\compare_uavdt_M0101.mp4"
"%PY%" scripts\demo_deployment.py --quiet > "%PRE%\deployment_comparison.txt"
type "%PRE%\deployment_comparison.txt"
goto back

:back
echo.
pause
goto menu

:end
endlocal
