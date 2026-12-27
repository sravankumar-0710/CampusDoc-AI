# CampusDoc AI — Windows Setup Helper
# Run in PowerShell: .\setup.ps1

Write-Host "=== CampusDoc AI Local Setup ===" -ForegroundColor Cyan

# 1. Check Python
if (Get-Command python -ErrorAction SilentlyContinue) {
    Write-Host "[OK] Python found: $(python --version)" -ForegroundColor Green
} else {
    Write-Host "[MISSING] Python 3.10+ is required. Install from https://python.org" -ForegroundColor Red
    exit 1
}

# 2. Install Python dependencies
Write-Host "`nInstalling Python packages from requirements.txt..." -ForegroundColor Yellow
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. Check Ollama (PATH or default Windows install location)
$ollamaCmd = $null
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    $ollamaCmd = (Get-Command ollama).Source
} elseif (Test-Path "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe") {
    $ollamaCmd = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
}

if ($ollamaCmd) {
    Write-Host "`n[OK] Ollama found: $(& $ollamaCmd --version)" -ForegroundColor Green
} else {
    Write-Host "`n[INFO] Ollama not found. Installing via winget..." -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install --id Ollama.Ollama -e
        Write-Host "`nClose and reopen PowerShell after Ollama finishes installing, then run .\setup.ps1 again." -ForegroundColor Cyan
        exit 0
    } else {
        Write-Host "Please install Ollama from https://ollama.com/download" -ForegroundColor Red
        exit 1
    }
}

# 4. Ensure Ollama server is reachable before pulling models
try {
    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
} catch {
    Write-Host "`n[INFO] Starting Ollama server in background..." -ForegroundColor Yellow
    Start-Process -FilePath $ollamaCmd -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 3
}

# 5. Pull small local models (<4B LLM + embeddings)
Write-Host "`nPulling qwen2.5:3b (local LLM, <4B params)..." -ForegroundColor Yellow
& $ollamaCmd pull qwen2.5:3b

Write-Host "`nPulling nomic-embed-text (local embedding model)..." -ForegroundColor Yellow
& $ollamaCmd pull nomic-embed-text

# 6. Generate sample 44-page university PDF if missing
if (-not (Test-Path "sample_docs\AI_DS_Academic_Handbook_Sample.pdf")) {
    Write-Host "`nGenerating 44-page sample university handbook..." -ForegroundColor Yellow
    python -m src.sample_pdf
}

Write-Host "`n=== Setup Complete! ===" -ForegroundColor Green
Write-Host "Launch the app with: streamlit run app.py" -ForegroundColor Cyan
