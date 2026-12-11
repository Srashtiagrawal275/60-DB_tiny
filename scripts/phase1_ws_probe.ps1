# Phase 1 probe of the 60db STT WebSocket API (wss://api.60db.ai/ws/stt).
# Streams one 16 kHz mono s16le raw file in real time (60 ms chunks), logs every server
# message with its arrival time, and appends the audio duration to the shared budget ledger.
# The API key is read from SIXTYDB_API_KEY in the project .env and is never printed.
param(
    [Parameter(Mandatory = $true)][string]$RawPcm16k,
    [string]$SourceName = "unknown",
    [double]$BudgetSec = 300
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $project 'experiments\phase1_api_check'
$ledgerPath = Join-Path $outDir 'budget_ledger.json'
$logPath = Join-Path $outDir 'ws_messages.jsonl'

$bytes = [IO.File]::ReadAllBytes($RawPcm16k)
$durSec = [Math]::Round($bytes.Length / 32000.0, 2)
$ledger = Get-Content $ledgerPath -Raw -Encoding UTF8 | ConvertFrom-Json
$used = ($ledger.calls | Measure-Object sec -Sum).Sum
"Already used: $used s | planned: $durSec s | budget: $BudgetSec s"
if ($used + $durSec -gt $BudgetSec) { throw "Refusing: cumulative audio would exceed budget" }

$key = ((Get-Content (Join-Path $project '.env')) | Where-Object { $_ -match '^SIXTYDB_API_KEY=' } | Select-Object -First 1).Split('=', 2)[1].Trim().Trim('"', "'")
$ws = New-Object System.Net.WebSockets.ClientWebSocket
$ct = [Threading.CancellationToken]::None
$ws.ConnectAsync([Uri]("wss://api.60db.ai/ws/stt?apiKey=" + [Uri]::EscapeDataString($key)), $ct).Wait()
$key = $null

$sw = [Diagnostics.Stopwatch]::StartNew()
$buf = New-Object byte[] 65536
$sb = New-Object Text.StringBuilder
$messages = New-Object System.Collections.ArrayList
$script:pending = $null

function Send-Json($obj) {
    $b = [Text.Encoding]::UTF8.GetBytes(($obj | ConvertTo-Json -Compress -Depth 5))
    $ws.SendAsync((New-Object ArraySegment[byte] -ArgumentList (, $b)), 'Text', $true, $ct).Wait()
}
function Receive-Ready {
    # Drain any completed receives without blocking.
    while ($true) {
        if ($null -eq $script:pending) { $script:pending = $ws.ReceiveAsync((New-Object ArraySegment[byte] -ArgumentList (, $buf)), $ct) }
        if (-not $script:pending.IsCompleted) { return }
        $r = $script:pending.Result; $script:pending = $null
        if ($r.MessageType -eq 'Close') { return 'closed' }
        [void]$sb.Append([Text.Encoding]::UTF8.GetString($buf, 0, $r.Count))
        if ($r.EndOfMessage) {
            $text = $sb.ToString(); [void]$sb.Clear()
            [void]$messages.Add([pscustomobject]@{ t_ms = $sw.ElapsedMilliseconds; raw = $text })
        }
    }
}
function Wait-For($type, $timeoutMs) {
    $deadline = $sw.ElapsedMilliseconds + $timeoutMs
    while ($sw.ElapsedMilliseconds -lt $deadline) {
        if ((Receive-Ready) -eq 'closed') { return $false }
        if ($messages | Where-Object { $_.raw -match ('"type"\s*:\s*"' + $type + '"') }) { return $true }
        Start-Sleep -Milliseconds 20
    }
    return $false
}

[void](Wait-For 'connected' 10000)
Send-Json @{ type = 'start'; languages = $null; config = @{ encoding = 'linear'; sample_rate = 16000; utterance_end_ms = 1000; interim_results_frequency = 300; diarize = $false } }
if (-not (Wait-For 'session_started' 15000)) { throw "No session_started received" }

$tAudioStart = $sw.ElapsedMilliseconds
$chunk = 1920  # 60 ms at 16 kHz s16le
for ($o = 0; $o -lt $bytes.Length; $o += $chunk) {
    $n = [Math]::Min($chunk, $bytes.Length - $o)
    $b64 = [Convert]::ToBase64String($bytes, $o, $n)
    Send-Json @{ type = 'audio'; audio = $b64; encoding = 'linear'; sample_rate = 16000; timestamp = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() }
    [void](Receive-Ready)
    $target = $tAudioStart + [int](($o + $n) / 32.0)
    $sleep = $target - $sw.ElapsedMilliseconds; if ($sleep -gt 0) { Start-Sleep -Milliseconds $sleep }
}
$tAudioEnd = $sw.ElapsedMilliseconds
Send-Json @{ type = 'finalize' }
[void](Wait-For 'turn_complete' 8000)
Send-Json @{ type = 'stop' }
[void](Wait-For 'session_stopped' 5000)
try { $ws.CloseAsync('NormalClosure', 'done', $ct).Wait(3000) | Out-Null } catch {}

# Save log with times relative to the first audio chunk.
$lines = foreach ($m in $messages) { (@{ t_rel_audio_start_ms = ($m.t_ms - $tAudioStart); msg = ($m.raw | ConvertFrom-Json) } | ConvertTo-Json -Compress -Depth 8) }
[IO.File]::WriteAllLines($logPath, [string[]]$lines, (New-Object Text.UTF8Encoding $false))

$ledger.calls += [pscustomobject]@{ file = "$SourceName (websocket)"; sec = $durSec; status = 'ws'; timestamp_utc = (Get-Date).ToUniversalTime().ToString('o') }
$ledger.audio_sent_sec = [Math]::Round((($ledger.calls | Measure-Object sec -Sum).Sum), 2)
[IO.File]::WriteAllText($ledgerPath, ($ledger | ConvertTo-Json -Depth 5), (New-Object Text.UTF8Encoding $false))

"Audio streamed: $durSec s in $([Math]::Round(($tAudioEnd - $tAudioStart)/1000.0,2)) s wall | messages: $($messages.Count)"
"Message types: " + (($messages | ForEach-Object { ($_.raw | ConvertFrom-Json).type } | Group-Object | ForEach-Object { "$($_.Name)=$($_.Count)" }) -join ', ')
"Cumulative audio sent (all runs): $($ledger.audio_sent_sec) s / $BudgetSec s"
