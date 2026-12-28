@echo off
rem Prepares Python on this computer: pyenv-win, Python 3.13, and .venv with the packages in requirements.txt.
rem reconstruct.bat and view.bat call it; it does nothing once everything is in place.
rem Everything it adds stays in this folder, unless you already have pyenv-win (then Python goes there).
setlocal EnableExtensions
set "HERE=%~dp0"
set "VENV=%HERE%.venv"
if exist "%VENV%\ready.txt" (
    fc /b "%VENV%\ready.txt" "%HERE%requirements.txt" >nul 2>&1 && exit /b 0
)
if exist "%VENV%\Scripts\python.exe" goto packages

echo.
echo == 1/3 Python 3.13 through pyenv-win
where pyenv >nul 2>&1 && goto havepyenv
set "PYENV=%HERE%.pyenv\pyenv-win\"
set "PYENV_ROOT=%PYENV%"
set "PYENV_HOME=%PYENV%"
if not exist "%PYENV%bin\pyenv.bat" (
    echo pyenv-win is not installed: downloading it into %HERE%.pyenv
    if not exist "%HERE%.pyenv" mkdir "%HERE%.pyenv"
    curl.exe -fsSL -o "%HERE%.pyenv\pyenv-win.zip" https://github.com/pyenv-win/pyenv-win/archive/refs/heads/master.zip || goto failed
    "%SystemRoot%\System32\tar.exe" -xf "%HERE%.pyenv\pyenv-win.zip" --strip-components=1 -C "%HERE%.pyenv" || goto failed
)
set "PATH=%PYENV%bin;%PYENV%shims;%PATH%"
:havepyenv
set "VERSION="
for /f "tokens=1" %%v in ('pyenv install --list ^| findstr /r /c:"^ *3\.13\.[0-9][0-9]* *$"') do set "VERSION=%%v"
if not defined VERSION (
    echo pyenv does not list Python 3.13. Update it with: pyenv update
    exit /b 1
)
echo installing Python %VERSION% ...
call pyenv install -q -s %VERSION%
set "PREFIX="
if defined PYENV if exist "%PYENV%versions\%VERSION%\python.exe" set "PREFIX=%PYENV%versions\%VERSION%"
if defined PYENV if exist "%PYENV%\versions\%VERSION%\python.exe" set "PREFIX=%PYENV%\versions\%VERSION%"
if not defined PREFIX if exist "%USERPROFILE%\.pyenv\pyenv-win\versions\%VERSION%\python.exe" set "PREFIX=%USERPROFILE%\.pyenv\pyenv-win\versions\%VERSION%"
if not defined PREFIX (
    echo Python %VERSION% was not installed by pyenv.
    goto failed
)
"%PREFIX%\python.exe" -m venv "%VENV%" || goto failed

:packages
echo.
echo == 2/3 Blender, PyTorch and the other packages (about 1 GB to download)
"%VENV%\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r "%HERE%requirements.txt" || goto failed
echo.
echo == 3/3 Checking
"%VENV%\Scripts\python.exe" -c "import bpy, torch, numba, cv2, skimage, anthropic; print('Blender', bpy.app.version_string, 'and PyTorch', torch.__version__, 'are ready')" || goto failed
copy /b /y "%HERE%requirements.txt" "%VENV%\ready.txt" >nul
exit /b 0

:failed
echo.
echo The setup did not finish; the message above says why. Run the command again to continue.
exit /b 1
