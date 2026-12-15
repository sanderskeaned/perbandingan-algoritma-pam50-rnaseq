<#
.SYNOPSIS
  Paket baru kode + empat parquet tervalidasi untuk Colab CPU.
  Tidak menimpa/menghapus paket lama. Hasil/cache historis tidak diimpor ke run baru.
.EXAMPLE
  .\pack_for_transfer.ps1 -UntukColab
.EXAMPLE
  .\pack_for_transfer.ps1 -UntukColab -OutputRoot C:\bundel-skripsi
#>
param(
    [switch]$SertakanDataMentah,
    [switch]$TanpaCache,
    [switch]$UntukColab,
    [string]$OutputRoot = ""
)
$ErrorActionPreference = "Stop"
$legacyOptions = $SertakanDataMentah -or $TanpaCache
if (-not $UntukColab -or $legacyOptions) {
    throw "Mode paket lama untuk resume results/ 65 sel tidak kompatibel dengan run_id baru. Gunakan -UntukColab tanpa -TanpaCache/-SertakanDataMentah. Artefak historis tetap tersimpan; lihat PANDUAN_PINDAH_KOMPUTER.md."
}
$sourceRoot = [System.IO.Path]::GetFullPath($PSScriptRoot).TrimEnd('\')
if (-not $OutputRoot) { $OutputRoot = Join-Path (Split-Path $sourceRoot -Parent) "paket_skripsi" }
$outputRootPath = [System.IO.Path]::GetFullPath($OutputRoot)
$outputRootCompare = $outputRootPath.TrimEnd('\')
if ($outputRootCompare.Equals($sourceRoot, [System.StringComparison]::OrdinalIgnoreCase) -or
    $outputRootCompare.StartsWith($sourceRoot + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "OutputRoot harus di luar folder proyek agar bundel tidak mengemas dirinya sendiri."
}
$batchId = (Get-Date -Format "yyyyMMdd-HHmmss") + "-" + [guid]::NewGuid().ToString("N").Substring(0,8)
$packagePath = Join-Path $outputRootPath ("skripsi-" + $batchId)
if (Test-Path -LiteralPath $packagePath) { throw "Paket sudah ada: $packagePath" }
New-Item -ItemType Directory -Path $packagePath | Out-Null

$requiredFiles = @(
    "pyproject.toml", "uv.lock", "pipeline/config.py", "pipeline/orchestrator.py",
    "pipeline/execution/__init__.py", "pipeline/execution/__main__.py",
    "pipeline/execution/identity.py", "pipeline/execution/locking.py",
    "pipeline/execution/store.py", "pipeline/execution/snapshots.py",
    "pipeline/validation.py", "pipeline/gates/run_all.py",
    "pipeline/reporting/descriptive.py",
    "colab/Skripsi_PAM50_Colab.ipynb", "colab/README_COLAB.md",
    "data/processed/counts_raw_n800.parquet", "data/processed/gene_meta_n800.parquet",
    "data/processed/labels_n800.parquet", "data/processed/sample_meta_final.parquet"
)
foreach ($relative in $requiredFiles) {
    if (-not (Test-Path -LiteralPath (Join-Path $sourceRoot $relative) -PathType Leaf)) {
        throw "Berkas wajib tidak ada: $relative. Paket parsial dipertahankan di $packagePath"
    }
}
$selected = [System.Collections.Generic.Dictionary[string,string]]::new()
$legacyNames = @("build_expression_matrix.py", "filter_genes.py", "test_full_pipeline.py")
foreach ($folder in @("pipeline", "colab")) {
    Get-ChildItem -LiteralPath (Join-Path $sourceRoot $folder) -Recurse -File |
        Where-Object { $_.FullName -notmatch '[\\/](?:__pycache__|\.pytest_cache|\.ipynb_checkpoints)[\\/]' -and
                       $_.Extension -ne ".pyc" -and $_.Name -notin $legacyNames } |
        ForEach-Object {
            $relative = $_.FullName.Substring($sourceRoot.Length + 1).Replace('\', '/')
            $selected[$relative] = $_.FullName
        }
}
foreach ($relative in @("pyproject.toml", "uv.lock") +
                       ($requiredFiles | Where-Object { $_.StartsWith("data/") })) {
    $selected[$relative] = Join-Path $sourceRoot $relative
}
$entries = @()
foreach ($relative in ($selected.Keys | Sort-Object)) {
    $destination = Join-Path $packagePath $relative
    New-Item -ItemType Directory -Path (Split-Path $destination -Parent) -Force | Out-Null
    Copy-Item -LiteralPath $selected[$relative] -Destination $destination
    $sourceHash = (Get-FileHash -LiteralPath $selected[$relative] -Algorithm SHA256).Hash.ToLowerInvariant()
    $copyHash = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($sourceHash -ne $copyHash) { throw "Hash salinan berbeda: $relative" }
    $entries += [ordered]@{ path=$relative; sha256=$copyHash; size=(Get-Item -LiteralPath $destination).Length }
}
$manifest = [ordered]@{
    bundle_version=2; bundle_id=$batchId; created_at_utc=[datetime]::UtcNow.ToString("o")
    runtime_target="CPU"; results_included=$false; cache_included=$false; files=$entries
}
$manifestPath = Join-Path $packagePath "bundle_manifest.json"
[System.IO.File]::WriteAllText($manifestPath, ($manifest | ConvertTo-Json -Depth 8), [System.Text.UTF8Encoding]::new($false))
if ($UntukColab) {
    Add-Type -AssemblyName System.IO.Compression | Out-Null
    Add-Type -AssemblyName System.IO.Compression.FileSystem | Out-Null
    $zipPath = Join-Path $outputRootPath ("bundel_colab-" + $batchId + ".zip")
    $zip = [System.IO.Compression.ZipFile]::Open($zipPath, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        Get-ChildItem -LiteralPath $packagePath -Recurse -File | ForEach-Object {
            $relative = $_.FullName.Substring($packagePath.Length + 1).Replace('\', '/')
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $zip, $_.FullName, $relative, [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
        }
    } finally { $zip.Dispose() }
    $zip = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        $names = @($zip.Entries | ForEach-Object { $_.FullName })
        if (($names | Select-Object -Unique).Count -ne $names.Count) { throw "Nama ZIP duplikat" }
        $expectedNames = @($entries | ForEach-Object { $_.path }) + @("bundle_manifest.json")
        $sortedNames = (@($names | Sort-Object) -join "`n")
        $sortedExpectedNames = (@($expectedNames | Sort-Object) -join "`n")
        if ($sortedNames -ne $sortedExpectedNames) {
            throw "Daftar entri ZIP tidak sama dengan manifest"
        }
        foreach ($entry in $zip.Entries) {
            if ($entry.FullName.Contains('\') -or $entry.FullName.StartsWith('/') -or
                $entry.FullName.Split('/') -contains '..') { throw "Entri ZIP tidak aman: $($entry.FullName)" }
        }
        foreach ($record in $entries) {
            $entry = $zip.GetEntry($record.path)
            if ($null -eq $entry -or $entry.Length -ne $record.size) { throw "ZIP tidak lengkap: $($record.path)" }
            $stream = $entry.Open()
            $sha = [System.Security.Cryptography.SHA256]::Create()
            try { $actualHash = ([BitConverter]::ToString($sha.ComputeHash($stream))).Replace('-', '').ToLowerInvariant() }
            finally { $stream.Dispose(); $sha.Dispose() }
            if ($actualHash -ne $record.sha256) { throw "Hash ZIP tidak cocok: $($record.path)" }
        }
        if ($null -eq $zip.GetEntry("bundle_manifest.json")) { throw "Manifest ZIP tidak ada" }
    } finally { $zip.Dispose() }
    Write-Host "ZIP tervalidasi: $zipPath"
}
Write-Host "Folder paket tervalidasi: $packagePath"
Write-Host "Paket lama tetap ada. Cache dan hasil historis tidak disertakan; pindahkan progres hanya lewat checkpoint run yang tervalidasi."
