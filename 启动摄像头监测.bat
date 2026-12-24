@echo off
title 施工现场安全帽实时监测
cd /d "%~dp0"

set "PY=%USERPROFILE%\anaconda3\envs\Dr.xiao\python.exe"
if not exist "%PY%" set "PY=python"

rem 静默 OpenCV 摄像头探测告警
set "OPENCV_LOG_LEVEL=SILENT"

echo ================================================
echo   施工现场安全帽实时监测
echo   绿=安全帽  橙=非安全帽  红=未戴帽子
echo   窗口内按 q 退出 / s 截图 / 空格暂停
echo ================================================
echo.

"%PY%" "启动摄像头.py" %*

echo.
echo 程序已结束，按任意键关闭窗口。
pause >nul
