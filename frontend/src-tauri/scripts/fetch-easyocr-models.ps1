[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$tauriRoot = Split-Path -Parent $PSScriptRoot
$resourceRoot = Join-Path $tauriRoot "resources\easyocr"
$manifestPath = Join-Path $resourceRoot "manifest.json"

if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "EasyOCR resource manifest not found: $manifestPath"
}

$manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
$temporaryBase = [System.IO.Path]::GetTempPath()
$temporaryRoot = Join-Path $temporaryBase ("manga-translator-easyocr-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $temporaryRoot | Out-Null

try {
    foreach ($model in $manifest.models) {
        $archivePath = Join-Path $temporaryRoot ($model.name + ".zip")
        Write-Host "Downloading $($model.name) from the official EasyOCR release..."
        Invoke-WebRequest -UseBasicParsing -Uri $model.source.url -OutFile $archivePath

        $archive = Get-Item -LiteralPath $archivePath
        $archiveHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $archivePath).Hash.ToLowerInvariant()
        if (
            $archive.Length -ne [int64]$model.source.archive_size_bytes -or
            $archiveHash -ne $model.source.archive_sha256
        ) {
            throw "Archive verification failed for $($model.name)"
        }

        $extractRoot = Join-Path $temporaryRoot ($model.name + "-expanded")
        Expand-Archive -LiteralPath $archivePath -DestinationPath $extractRoot
        $sourcePath = Join-Path $extractRoot $model.file.path
        if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) {
            throw "Official archive is missing $($model.file.path)"
        }

        $targetPath = Join-Path $resourceRoot $model.file.path
        Copy-Item -Force -LiteralPath $sourcePath -Destination $targetPath
        $installed = Get-Item -LiteralPath $targetPath
        $installedHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $targetPath).Hash.ToLowerInvariant()
        $installedMd5 = (Get-FileHash -Algorithm MD5 -LiteralPath $targetPath).Hash.ToLowerInvariant()
        if (
            $installed.Length -ne [int64]$model.file.size_bytes -or
            $installedHash -ne $model.file.sha256 -or
            $installedMd5 -ne $model.file.md5
        ) {
            throw "Installed model verification failed for $($model.name)"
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

Write-Host "EasyOCR resources are ready at $resourceRoot"
