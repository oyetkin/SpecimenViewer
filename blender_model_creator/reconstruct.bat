@echo off
rem reconstruct.bat 360image_composite.png output.blend [--ply] [more options, see --help]
setlocal
call "%~dp0setup_env.bat" || exit /b 1
set "PYTHONUTF8=1"
"%~dp0.venv\Scripts\python.exe" -u "%~dp0blender_model_creator.py" %*
exit /b %ERRORLEVEL%
