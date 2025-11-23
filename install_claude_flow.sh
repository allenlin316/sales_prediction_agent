#!/bin/bash

echo "=================================="
echo "Installing Claude-Flow for Rossmann Sales Prediction"
echo "=================================="

# 檢查 Node.js
echo ""
echo "[1/5] Checking Node.js..."
if command -v node &> /dev/null; then
    echo "  ✓ Node.js found: $(node --version)"
else
    echo "  ✗ Node.js not found!"
    echo "  Please install Node.js from: https://nodejs.org/"
    exit 1
fi

# 檢查 npm
echo ""
echo "[2/5] Checking npm..."
if command -v npm &> /dev/null; then
    echo "  ✓ npm found: $(npm --version)"
else
    echo "  ✗ npm not found!"
    exit 1
fi

# 安裝 claude-flow
echo ""
echo "[3/5] Installing claude-flow..."
npm install -g @ruvnet/claude-flow

if [ $? -eq 0 ]; then
    echo "  ✓ claude-flow installed successfully"
else
    echo "  ✗ claude-flow installation failed"
    echo "  Try: sudo npm install -g @ruvnet/claude-flow"
    exit 1
fi

# 驗證安裝
echo ""
echo "[4/5] Verifying claude-flow installation..."
if command -v claude-flow &> /dev/null; then
    echo "  ✓ claude-flow verified: $(claude-flow --version)"
else
    echo "  ✗ claude-flow not found in PATH"
    exit 1
fi

# 安裝 Python 依賴
echo ""
echo "[5/5] Installing Python dependencies..."
pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "  ✓ Python dependencies installed"
else
    echo "  ⚠ Some Python dependencies may have failed"
fi

echo ""
echo "=================================="
echo "✓ Installation Complete!"
echo "=================================="
echo ""
echo "Next steps:"
echo "  1. Set your Claude API key:"
echo "     export ANTHROPIC_API_KEY='your-claude-api-key'"
echo ""
echo "  2. Set your Kaggle credentials (if needed):"
echo "     export KAGGLE_USERNAME='your-username'"
echo "     export KAGGLE_KEY='your-api-key'"
echo ""
echo "  3. Run the workflow:"
echo "     python run_claude_flow_mle_star.py"
echo ""
echo "=================================="
