@echo off
REM Quick setup script for LibreChat Deep Search Agent
REM Run this in PowerShell or Command Prompt

echo ========================================
echo LibreChat Deep Search Agent Setup
echo ========================================
echo.

REM Check if we're in the right directory
if not exist "mcp-server\server.py" (
    echo Error: Please run this script from the librechat-deep-search directory
    pause
    exit /b 1
)

echo Step 1: Installing MCP server dependencies...
cd mcp-server
pip install -r requirements.txt
if errorlevel 1 (
    echo Error: Failed to install Python dependencies
    echo Please ensure Python is installed and in PATH
    pause
    exit /b 1
)
cd ..

echo.
echo Step 2: Creating .env file...
if exist ".env" (
    echo .env file already exists, skipping
) else (
    copy .env.example .env
    echo .env file created. Please edit it with your API keys.
    echo.
    echo To get free Groq API key:
    echo 1. Go to https://console.groq.com/
    echo 2. Sign up and create API key
    echo 3. Edit .env file and add your key
)

echo.
echo Step 3: Starting MCP server...
echo The MCP server will start in a new window
start "MCP Server" cmd /k "cd mcp-server && python server.py"

echo.
echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo Next steps:
echo 1. Edit .env file with your Groq API key (or use Ollama)
echo 2. Copy librechat.yaml to your LibreChat directory
echo 3. Copy .env to your LibreChat directory
echo 4. Restart LibreChat: docker-compose up -d
echo 5. Create Deep Research Agent in LibreChat UI
echo.
echo See QUICKSTART.md for detailed instructions
echo.
pause
