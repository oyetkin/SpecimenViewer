@echo off
rem view.bat output.ply   or   view.bat output.blend
setlocal
call "%~dp0setup_env.bat" || exit /b 1
"%~dp0.venv\Scripts\python.exe" -u "%~dp0view.py" %*
exit /b %ERRORLEVEL%
