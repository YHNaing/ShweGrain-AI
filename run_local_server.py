"""
ShweGrain-AI Local & Wi-Fi LAN Server Launcher
  - Hosts the Offline Rice Inspection Workbench on both:
      * Local PC:  http://127.0.0.1:8000
      * Same Wi-Fi / Hotspot (iPhone / Tablet / Judge Laptop): http://<LAN-IP>:8000
  - Pre-loads Dual-GPU / Single-GPU PyTorch models into memory at startup so the first
    inspection completes in ~1.3 seconds with zero cold-start delay.
"""

from __future__ import annotations

import argparse
import socket
import webbrowser
from pathlib import Path

import torch
import uvicorn


def get_lan_ip() -> str:
    """Return the active Wi-Fi / Ethernet LAN IPv4 address, ignoring VPN/Wintun adapters."""
    import re
    import subprocess

    try:
        out = subprocess.check_output(["ipconfig"], text=True, encoding="utf-8", errors="ignore")
        blocks = re.split(r"\r?\n(?=\S.*adapter )", out)
        best_ip = None
        for blk in blocks:
            low = blk.lower()
            if any(v in low for v in ("vpn", "wintun", "virtual", "vmware", "vbox", "wsl", "bluetooth")):
                continue
            m_ip = re.search(r"IPv4 Address[.\s]*:\s*([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)", blk)
            m_gw = re.search(r"Default Gateway[.\s]*:\s*([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)", blk)
            if m_ip and m_gw:
                return m_ip.group(1)
            if m_ip and not best_ip:
                best_ip = m_ip.group(1)
        if best_ip:
            return best_ip
    except Exception:
        pass

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.168.100.1", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def is_port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Start ShweGrain-AI Local Inspection Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0 for PC + LAN)")
    parser.add_argument("--port", type=int, default=8000, help="Preferred TCP port (default: 8000)")
    parser.add_argument("--open-browser", action="store_true", help="Open local browser automatically")
    args = parser.parse_args()

    if not Path("weights/best_shwegrain_convnext_small.pt").exists() and not Path("weights/best_shwegrain_cls.pt").exists():
        from download_weights import download_all
        download_all()

    port = args.port
    if not is_port_free(port):
        for candidate in (8001, 8080, 8888):
            if is_port_free(candidate):
                print(f"[Notice] Port {port} is already in use; switching to port {candidate}.")
                port = candidate
                break

    lan_ip = get_lan_ip()
    gpu_summary = "CPU Mode"
    if torch.cuda.is_available():
        names = [f"GPU {i}: {torch.cuda.get_device_name(i)}" for i in range(torch.cuda.device_count())]
        gpu_summary = " | ".join(names)

    print("=" * 72, flush=True)
    print("  ShweGrain-AI (ရွှေသီးနှံ AI) — Local Inspection Server", flush=True)
    print(f"  Compute : {gpu_summary}", flush=True)
    print("  Loading AI ensemble weights into memory (pre-warming)...", flush=True)

    import app as shwegrain_app
    shwegrain_app.get_inspector()

    print("-" * 72, flush=True)
    print(f"  Local PC Browser      : http://127.0.0.1:{port}", flush=True)
    if lan_ip != "127.0.0.1":
        print(f"  Phone / LAN Wi-Fi URL : http://{lan_ip}:{port}", flush=True)
    print("=" * 72, flush=True)

    if args.open_browser:
        webbrowser.open(f"http://127.0.0.1:{port}")

    uvicorn.run(shwegrain_app.app, host=args.host, port=port, log_level="info")


if __name__ == "__main__":
    main()
