# One-click launcher for the payload test console on the Raspberry Pi.
#
# Starts the console on the Pi if it is not running, opens an SSH tunnel to
# it, and opens the browser at http://localhost:8765. Keep this window open
# while you use the console; closing it disconnects. The console listens only
# on the Pi's localhost, so it is reachable through this tunnel and nowhere
# else.
#
# Needs the SSH key authorised on the Pi (see docs/raspberry_pi_setup.md).

param(
    [string]$PiHost = "raspberrypi3.local",
    [string]$User = "rpi3",
    [string]$Key = "$env:USERPROFILE\.ssh\id_ed25519_rpi",
    [int]$Port = 8765
)

$Host.UI.RawUI.WindowTitle = "Payload test console - Raspberry Pi"
$target = "$User@$PiHost"
$common = @("-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-i", $Key)

Write-Host "Connecting to $target ..."
ssh @common $target "sh ~/payload/scripts/start_pi_test_app.sh $Port"
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Could not start the console on the Pi. Is it powered, on the network, and is the SSH key authorised?" -ForegroundColor Red
    Read-Host "Press Enter to close"
    exit 1
}

# Free the local port if an earlier tunnel was left behind.
$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($busy) {
    Write-Host "Local port $Port is already in use - opening the existing connection."
} else {
    $tunnel = Start-Process ssh -ArgumentList ($common + @("-N", "-o", "ExitOnForwardFailure=yes",
                                                         "-L", "${Port}:127.0.0.1:${Port}", $target)) `
                               -PassThru -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds(15)
    while ((Get-Date) -lt $deadline) {
        if (Test-NetConnection 127.0.0.1 -Port $Port -InformationLevel Quiet -WarningAction SilentlyContinue) { break }
        Start-Sleep -Milliseconds 500
    }
}

Start-Process "http://localhost:$Port"

Write-Host ""
Write-Host "Console open at http://localhost:$Port" -ForegroundColor Green
Write-Host "Keep this window open while you use it. Press Enter (or close the window) to disconnect."
Write-Host "The console keeps running on the Pi; Stop the test in the browser before disconnecting."
Read-Host | Out-Null

if ($tunnel -and -not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id -ErrorAction SilentlyContinue }
