"""HTTP CONNECT -> SOCKS5 forwarder for the CLI judges (claude -p, codex exec), stdlib only.

Claude Code hangs on a socks5h:// HTTPS_PROXY, but compute nodes on trillium / rorqual reach the internet
only through `ssh -D` (judge_tunnel in jobs/cluster_env.sh sets HTTPS_PROXY=socks5h://127.0.0.1:<port>).
`child_proxy_env` starts this forwarder once per process and points the CLI child at it.

module run: python -m crafter_env.socks_connect LISTEN_PORT SOCKS_PORT
"""
import asyncio
import atexit
import os
import socket
import struct
import subprocess
import sys
import time
SOCKS = 1080


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def socks_open(host: str, port: int):
    r, w = await asyncio.open_connection("127.0.0.1", SOCKS)
    w.write(b"\x05\x01\x00")
    await w.drain()
    if await r.readexactly(2) != b"\x05\x00":
        raise ConnectionError("socks: no-auth refused")
    name = host.encode()
    w.write(b"\x05\x01\x00\x03" + bytes([len(name)]) + name + struct.pack(">H", port))  # remote DNS (socks5h)
    await w.drain()
    head = await r.readexactly(4)
    if head[1] != 0:
        raise ConnectionError(f"socks: connect failed ({head[1]})")
    skip = {1: 4, 4: 16}.get(head[3])
    await r.readexactly((skip if skip else (await r.readexactly(1))[0]) + 2)
    return r, w


async def handle(cr, cw):
    try:
        line = await cr.readline()
        while (await cr.readline()) not in (b"\r\n", b"\n", b""):
            pass
        method, target, _ = line.decode().split(" ", 2)
        if method.upper() != "CONNECT":
            cw.write(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
            await cw.drain()
            cw.close()
            return
        host, _, port = target.rpartition(":")
        sr, sw = await socks_open(host.strip("[]"), int(port))
        cw.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await cw.drain()
        await asyncio.gather(pipe(cr, sw), pipe(sr, cw))
    except Exception:
        try:
            cw.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            cw.close()
        except Exception:
            pass


async def serve(listen: int):
    server = await asyncio.start_server(handle, "127.0.0.1", listen)
    async with server:
        await server.serve_forever()


_proxy_url: str | None = None


def local_connect_proxy() -> str | None:
    """The http:// proxy URL a CLI child should use: CLI_JUDGE_HTTPS_PROXY if set; else, when this process's
    HTTPS_PROXY is a socks5(h) URL on 127.0.0.1, a CONNECT->SOCKS forwarder started once per process (a
    subprocess, killed with the process); else None (the child keeps the inherited proxy settings)."""
    global _proxy_url
    if os.environ.get("CLI_JUDGE_HTTPS_PROXY"):
        return os.environ["CLI_JUDGE_HTTPS_PROXY"]
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""
    if not proxy.startswith("socks5"):
        return None
    if _proxy_url is None:
        socks_port = int(proxy.rsplit(":", 1)[1].strip("/"))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        proc = subprocess.Popen([sys.executable, "-m", "crafter_env.socks_connect", str(port), str(socks_port)],
                                stdin=subprocess.DEVNULL, start_new_session=False)
        atexit.register(proc.kill)
        for _ in range(600):  # the child imports crafter_env first: allow up to a minute
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        _proxy_url = f"http://127.0.0.1:{port}"
    return _proxy_url


def child_proxy_env(env: dict[str, str]) -> dict[str, str]:
    """Point a CLI child's proxy variables at local_connect_proxy() (no-op when there is none)."""
    url = local_connect_proxy()
    if url:
        for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            env.pop(k, None)
        env["HTTPS_PROXY"] = env["https_proxy"] = url
    return env


if __name__ == "__main__":
    SOCKS = int(sys.argv[2])
    asyncio.run(serve(int(sys.argv[1])))
