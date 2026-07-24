[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$tauriRoot = Split-Path -Parent $PSScriptRoot
$resourceRoot = Join-Path $tauriRoot "resources\paddleocr"
$manifestPath = Join-Path $resourceRoot "manifest.json"

if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "PaddleOCR resource manifest not found: $manifestPath"
}

$manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
$temporaryBase = [System.IO.Path]::GetTempPath()
$temporaryRoot = Join-Path $temporaryBase ("manga-translator-paddleocr-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $temporaryRoot | Out-Null

try {
    foreach ($model in $manifest.models) {
        $archivePath = Join-Path $temporaryRoot ($model.name + ".tar")
        Write-Host "Downloading $($model.name) from the official Paddle model host..."
        Invoke-WebRequest -UseBasicParsing -Uri $model.source.url -OutFile $archivePath

        $archive = Get-Item -LiteralPath $archivePath
        if ($archive.Length -ne [int64]$model.source.archive_size_bytes) {
            throw "Archive size mismatch for $($model.name): expected $($model.source.archive_size_bytes), got $($archive.Length)"
        }
        $archiveHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $archivePath).Hash.ToLowerInvariant()
        if ($archiveHash -ne $model.source.archive_sha256) {
            throw "Archive SHA-256 mismatch for $($model.name): $archiveHash"
        }

        $extractRoot = Join-Path $temporaryRoot ($model.name + "-expanded")
        New-Item -ItemType Directory -Path $extractRoot | Out-Null
        & tar.exe -xf $archivePath -C $extractRoot
        if ($LASTEXITCODE -ne 0) {
            throw "Could not extract the official archive for $($model.name)"
        }

        $sourceDirectory = Join-Path $extractRoot $model.source.archive_root
        $targetDirectory = Join-Path $resourceRoot $model.directory
        New-Item -ItemType Directory -Force -Path $targetDirectory | Out-Null

        foreach ($file in $model.files) {
            $sourcePath = Join-Path $sourceDirectory $file.path
            $targetPath = Join-Path $targetDirectory $file.path
            if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) {
                throw "Official archive is missing $($model.name)/$($file.path)"
            }
            Copy-Item -Force -LiteralPath $sourcePath -Destination $targetPath

            $installed = Get-Item -LiteralPath $targetPath
            $installedHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $targetPath).Hash.ToLowerInvariant()
            if ($installed.Length -ne [int64]$file.size_bytes -or $installedHash -ne $file.sha256) {
                throw "Installed model verification failed for $($model.name)/$($file.path)"
            }
        }
        Write-Host "Verified $($model.name)."
    }
}
finally {
    $resolvedTemporaryRoot = [System.IO.Path]::GetFullPath($temporaryRoot)
    $resolvedTemporaryBase = [System.IO.Path]::GetFullPath($temporaryBase)
    if ($resolvedTemporaryRoot.StartsWith($resolvedTemporaryBase, [System.StringComparison]::OrdinalIgnoreCase)) {
        Remove-Item -Recurse -Force -LiteralPath $resolvedTemporaryRoot -ErrorAction SilentlyContinue
    }
}

Write-Host "PaddleOCR ONNX resources are ready at $resourceRoot"
