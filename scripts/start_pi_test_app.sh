#!/bin/sh
# Start the payload test console on the Pi, unless it is already running.
# Used by launch_pi_test_app.ps1 on the laptop.
cd "$(dirname "$0")/.." || exit 1
PORT="${1:-8765}"

if pgrep -f "scripts/pi_test_app.py" > /dev/null; then
    echo "console already running"
else
    nohup venv/bin/python scripts/pi_test_app.py --port "$PORT" > pi_test_app.log 2>&1 < /dev/null &
    sleep 2
    if pgrep -f "scripts/pi_test_app.py" > /dev/null; then
        echo "console started"
    else
        echo "console failed to start:"
        tail -n 20 pi_test_app.log
        exit 1
    fi
fi
