@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Usage: "Export Transcript DB.bat" [archive.sqlite] [extra export flags, e.g. --prune --include-raw]
rem Without an argument the archive path comes from TRANSCRIPT_ARCHIVE_DB.

set "DB=%~1"
if defined DB shift
if not defined DB set "DB=%TRANSCRIPT_ARCHIVE_DB%"
if not defined DB (
    echo No archive path given.
    echo Pass one, e.g.  "Export Transcript DB.bat" "%%OneDrive%%\Transcripts\transcripts.sqlite"
    echo or set TRANSCRIPT_ARCHIVE_DB once:  setx TRANSCRIPT_ARCHIVE_DB "%%OneDrive%%\Transcripts\transcripts.sqlite"
    pause
    exit /b 2
)

set "EXE=transcript_browser_rs\target\release\transcript_browser.exe"
if not exist "%EXE%" (
    echo Building transcript_browser ^(release^)...
    pushd transcript_browser_rs
    cargo build --release
    popd
    if not exist "%EXE%" (
        echo Build failed. Install Rust from https://rustup.rs and try again.
        pause
        exit /b 1
    )
)

set "EXTRA="
:collect
if "%~1"=="" goto run
set "EXTRA=%EXTRA% %1"
shift
goto collect

:run
echo Exporting transcripts to "%DB%"...
"%EXE%" export --db "%DB%" %EXTRA%
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo Export failed ^(code %EXIT_CODE%^).
    pause
)
exit /b %EXIT_CODE%
