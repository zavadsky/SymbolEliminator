@echo off
setlocal
cd /d "%~dp0"

if not exist bin\Release mkdir bin\Release
if not exist obj\Release mkdir obj\Release

gcc -O3 -DNDEBUG -c libsais\libsais.c -o obj\Release\libsais.o
if errorlevel 1 exit /b 1
g++ -O3 -DNDEBUG -std=c++17 space_entropy.cpp obj\Release\libsais.o -o bin\Release\DistanceEntropy.exe
if errorlevel 1 exit /b 1

bin\Release\DistanceEntropy.exe --build-info
