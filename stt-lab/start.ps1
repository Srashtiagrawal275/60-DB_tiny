$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$tc = Join-Path $env:TEMP '60db-rust-standalone'
if (Test-Path "$tc/cargo/bin/cargo.exe") {
    $env:CARGO_HOME = Join-Path $tc 'cargo'
    $env:RUSTUP_HOME = Join-Path $tc 'rustup'
    $env:CARGO_TARGET_DIR = Join-Path $tc 'build'
    $env:PATH = "$tc\bin;$tc\cargo\bin;$env:PATH"
    $sysroot = rustc --print sysroot
    $env:PATH += ";$sysroot\lib\rustlib\x86_64-pc-windows-gnu\bin\self-contained"
}
if (!$env:TINYASR_DIR) { $env:TINYASR_DIR = Join-Path $env:TEMP '60db-e08-tinyasr' }
foreach ($asset in 'tinyasr.wasm','hi-mr-ur.tzf.gz','en-ru-uk.tzf.gz','gu-bn-pa-si-or-as.tzf.gz','ta-te-kn-ml.tzf.gz','silero_vad.onnx.gz') {
    if (!(Test-Path (Join-Path $env:TINYASR_DIR $asset))) { throw "Missing $asset. Set TINYASR_DIR to the local TinyASR folder." }
}
Get-Command node -ErrorAction Stop | Out-Null
cargo run --locked