# Point this backend at the ComfyUI running on your Colab GPU, then build the
# API workflows from the official MiniMax-H3 templates.
#
# Both values are printed by colab/h3_colab_setup.py when it says READY:
#   .\setup-colab.ps1 -Url https://xxxx.trycloudflare.com -Token abc123...
#
# Re-run it every time you start a fresh Colab session: the quick tunnel hands out
# a new hostname each time.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Url,
    [Parameter(Mandatory = $true)][string]$Token,
    [string[]]$Modes = @('t2v', 'i2v')
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$Url = $Url.TrimEnd('/')

# --- .env ---------------------------------------------------------------- #
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "created .env from .env.example"
}

$lines = Get-Content .env
$settings = [ordered]@{
    'H3_BACKEND'  = 'comfy'
    'COMFY_URL'   = $Url
    'COMFY_TOKEN' = $Token
}
foreach ($key in $settings.Keys) {
    $value = $settings[$key]
    if ($lines -match "^\s*$key=") {
        $lines = $lines -replace "^\s*$key=.*", "$key=$value"
    }
    else {
        $lines += "$key=$value"
    }
}
Set-Content .env -Value $lines -Encoding utf8
Write-Host "wrote COMFY_URL / COMFY_TOKEN into .env"

# --- venv ---------------------------------------------------------------- #
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
    Write-Host "creating .venv"
    python -m venv .venv
    & $py -m pip install -q --upgrade pip
    & $py -m pip install -q -r requirements.txt
}

# --- workflows ----------------------------------------------------------- #
# tpl2api asks the Colab ComfyUI for its node schemas, so this also proves the
# tunnel and the token actually work before you try to generate anything.
$env:COMFY_URL = $Url
$env:COMFY_TOKEN = $Token
Write-Host "building API workflows for: $($Modes -join ', ')"
& $py -m app.tpl2api @Modes
if ($LASTEXITCODE -ne 0) {
    throw "tpl2api failed. Check that the Colab cell still says READY and that the URL/token match."
}

Write-Host ""
Write-Host "Ready. Start the backend with .\run.ps1, then the frontend with npm run dev." -ForegroundColor Green
