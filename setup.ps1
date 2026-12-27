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

# 3. Check Ollama
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "`n[OK] Ollama found: $(ollama --version)" -ForegroundColor Green
} else {
    Write-Host "`n[INFO] Ollama not found in PATH. Installing via winget..." -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install --id Ollama.Ollama -e
        Write-Host "Restart PowerShell after Ollama finishes installing, then run:" -ForegroundColor Cyan
        Write-Host "  ollama pull qwen2.5:3b"
        Write-Host "  ollama pull nomic-embed-text"
        exit 0
    } else {
        Write-Host "Please install Ollama from https://ollama.com/download" -ForegroundColor Red
        exit 1
    }
}

# 4. Pull small local models (<4B LLM + embeddings)
Write-Host "`nPulling qwen2.5:3b (local LLM, <4B params)..." -ForegroundColor Yellow
ollama pull qwen2.5:3b

Write-Host "`nPulling nomic-embed-text (local embedding model)..." -ForegroundColor Yellow
ollama pull nomic-embed-text

# 5. Generate sample 44-page university PDF for instant testing
Write-Host "`nGenerating 44-page sample university handbook..." -ForegroundColor Yellow
python -m src.sample_pdf

Write-Host "`n=== Setup Complete! ===" -ForegroundColor Green
Write-Host "Launch the app with: streamlit run app.py" -ForegroundColor Cyan
