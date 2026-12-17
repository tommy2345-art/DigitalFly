# ============================================================================
# DigitalFly — download the canonical demo assets from GitHub Releases
# ============================================================================
# The 30-second video and the canonical FULL_BRAIN recording are large binary
# files and are deliberately kept out of Git. This script fetches them from
# the DigitalFly GitHub Release and extracts the recording.
#
#   .\scripts\fetch_demo_assets.ps1
#   .\scripts\fetch_demo_assets.ps1 -Force
# ============================================================================

[CmdletBinding()]
param(
    [string]$Repo = "tommy2345-art/DigitalFly",
    [string]$Tag = "digitalfly-v1.1.1-visualization",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$outDir = Join-Path $root "recordings\demo"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$assets = @{
    "DigitalFly_V1.1.1_VIS4_Demo_30s.mp4" = "5191d24ca6bd75d27306e978212021f2954b19e410c8d183cc9a4976cdc8bab4"
    "DigitalFly_V1.1.1_CanonicalDemo_FULL_BRAIN.zip" = "f7e04c45e5a6958204eb2c219ce53eece4f44391ed0e5be35ec3b8f24a7b5117"
}

Write-Host "Release: $Repo @ $Tag" -ForegroundColor Cyan
$releaseUri = "https://api.github.com/repos/$Repo/releases/tags/$Tag"
$release = Invoke-RestMethod -Uri $releaseUri -Headers @{
    "User-Agent" = "DigitalFly-fetch-demo"
    "Accept" = "application/vnd.github+json"
}

foreach ($name in $assets.Keys) {
    $target = Join-Path $outDir $name
    if ((Test-Path -LiteralPath $target) -and -not $Force) {
        Write-Host "Already present: $name" -ForegroundColor Yellow
        continue
    }
    $asset = $release.assets | Where-Object { $_.name -eq $name }
    if (-not $asset) {
        throw "Release asset not found: $name. See $releaseUri"
    }
    Write-Host "Downloading $name ($([math]::Round($asset.size / 1MB, 1)) MB)..." -ForegroundColor Cyan
    Invoke-WebRequest -UseBasicParsing -Uri $asset.browser_download_url -OutFile $target
    $hash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -ne $assets[$name]) {
        Remove-Item -LiteralPath $target -Force
        throw "SHA-256 mismatch for $name. Got $hash"
    }
    Write-Host "  SHA-256 OK" -ForegroundColor Green
}

$recordingDir = Join-Path $outDir "v1.1_canonical_full"
if (-not (Test-Path -LiteralPath $recordingDir)) {
    Write-Host "Extracting canonical recording..." -ForegroundColor Cyan
    Expand-Archive -LiteralPath (Join-Path $outDir "DigitalFly_V1.1.1_CanonicalDemo_FULL_BRAIN.zip") -DestinationPath $outDir -Force
} else {
    Write-Host "Recording already extracted: v1.1_canonical_full" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Demo assets ready under $outDir" -ForegroundColor Green
Write-Host "Run: .\scripts\run.ps1 2"
