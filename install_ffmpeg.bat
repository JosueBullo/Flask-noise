@echo off
echo Installing FFmpeg for audio processing...
echo.

REM Create directory
mkdir C:\ffmpeg 2>nul

REM Download FFmpeg
echo Downloading FFmpeg...
powershell -Command "Invoke-WebRequest -Uri 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl-shared.zip' -OutFile '%TEMP%\ffmpeg.zip'"

REM Extract
echo Extracting...
powershell -Command "Expand-Archive -Path '%TEMP%\ffmpeg.zip' -DestinationPath 'C:\ffmpeg' -Force"

REM Add to PATH
echo Adding to PATH...
setx PATH "%PATH%;C:\ffmpeg\bin"

echo.
echo ✅ FFmpeg installed to C:\ffmpeg
echo Please restart your terminal.
pause
