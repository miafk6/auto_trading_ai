@echo off
start "Server" python server.py
start "Bridge" python alpaca_live_bridge.py
echo Both services starting...