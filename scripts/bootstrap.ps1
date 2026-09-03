param(
    [switch]$StartServers,
    [string]$VenvDir = "",
    [string]$AnthropicKey = $null
)

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$projectRoot = Resolve-Path "$scriptDir\.."
$backend = Join-Path $projectRoot "backend"
$frontend = Join-Path $projectRoot "frontend"

# If a custom short venv directory was provided, use it. Otherwise default to backend\venv
if ($VenvDir -and $VenvDir.Trim() -ne "") {
    $venvPath = [System.IO.Path]::GetFullPath($VenvDir)
    if (-not (Test-Path $venvPath)) {
        New-Item -ItemType Directory -Force -Path $venvPath | Out-Null
    }
} else {
    $venvPath = Join-Path $backend "venv"
}

Write-Host "Creating backend virtualenv at $venvPath..."
python -m venv "$venvPath"

$pip = Join-Path $venvPath "Scripts\pip.exe"
if (-not (Test-Path $pip)) {
    Write-Host "pip not found in venv; attempting system pip install..."
    pip install -r (Join-Path $projectRoot "requirements.txt")
} else {
    & $pip install -r (Join-Path $projectRoot "requirements.txt")
}

# Ensure .env exists
$envFile = Join-Path $projectRoot ".env"
$envExample = Join-Path $projectRoot ".env.example"
if (-not (Test-Path $envFile) -and (Test-Path $envExample)) {
    Copy-Item $envExample $envFile
    Write-Host "Copied .env.example to .env"
}

# Handle ANTHROPIC_API_KEY: use provided param if set, otherwise prompt interactively
if ($AnthropicKey -ne $null) {
    $key = $AnthropicKey
} else {
    $key = Read-Host "Enter ANTHROPIC_API_KEY (leave empty to skip)"
}
# Treat whitespace-only input as empty
if ($key -ne $null) { $key = $key.Trim() } else { $key = "" }
if ($key -ne "") {
    $content = @()
    if (Test-Path $envFile) {
        $content = Get-Content $envFile -Raw
        if ($content -match "(?m)^ANTHROPIC_API_KEY=") {
            $content = $content -replace "(?m)^ANTHROPIC_API_KEY=.*", "ANTHROPIC_API_KEY=$key"
        } else {
            $content = $content + "`nANTHROPIC_API_KEY=$key"
        }
    } else {
        $content = "ANTHROPIC_API_KEY=$key"
    }
    $content | Set-Content $envFile
    Write-Host "Wrote ANTHROPIC_API_KEY to .env"
} else {
    Write-Host "Skipping ANTHROPIC_API_KEY setup."
}

Write-Host "Installing frontend npm dependencies..."
Push-Location $frontend
if (Test-Path "package-lock.json") {
    npm ci
} else {
    npm install
}
Pop-Location

Write-Host "Bootstrap complete."
Write-Host "To run the backend:"
Write-Host "  & \"$($backend)\venv\Scripts\python.exe\" -m uvicorn main:app --reload --port 8000"
Write-Host "To run the frontend:"
Write-Host "  cd frontend ; npm run dev"

if ($StartServers) {
    Write-Host "Starting backend server in background..."
    Start-Process -NoNewWindow -FilePath (Join-Path $backend "venv\Scripts\python.exe") -ArgumentList "-m","uvicorn","main:app","--reload","--port","8000"
    Write-Host "Starting frontend dev server in background..."
    Start-Process -NoNewWindow -FilePath "npm" -ArgumentList "run","dev" -WorkingDirectory $frontend
    Write-Host "Servers started as background processes (use Task Manager to stop)."
}
