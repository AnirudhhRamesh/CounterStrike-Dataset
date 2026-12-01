"""Ask CSDM to start playing a demo through a local connection."""

import base64
import hashlib
import json
import socket
import struct
import threading
import time
from contextlib import contextmanager


@contextmanager
def playback_server(demo):
    """Send the demo path to CSDM and close the connection after its reply."""
    stop, acknowledged = threading.Event(), threading.Event()

    # Put the demo path into the message format CSDM expects.
    payload = json.dumps({"name": "playdemo", "payload": str(demo)}).encode()
    if len(payload) < 126:
        frame = bytes([0x81, len(payload)]) + payload
    elif len(payload) < 65536:
        frame = bytes([0x81, 126]) + struct.pack("!H", len(payload)) + payload
    else:
        raise ValueError("Demo path is too long")

    # Accept connections only from inside this container.
    server = socket.socket()
    try:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 4574))
        server.listen(1)
        server.settimeout(0.25)
    except BaseException:
        server.close()
        raise

    def serve():
        """Wait for CSDM to connect and send the playback request."""
        while not stop.is_set():
            try:
                client, _ = server.accept()
            except socket.timeout:
                continue

            with client:
                client.settimeout(0.5)
                try:
                    # Read the connection request before exchanging WebSocket messages.
                    request = b""
                    while b"\r\n\r\n" not in request and not stop.is_set():

                        try:
                            data = client.recv(4096)
                        except socket.timeout:
                            continue
                        if not data or len(request) > 16384:
                            break
                        request += data

                    headers = request.decode("latin1").split("\r\n")
                    key = next(
                        (
                            h.split(":", 1)[1].strip()
                            for h in headers
                            if h.lower().startswith("sec-websocket-key:")
                        ),
                        None,
                    )
                    if not key:
                        continue

                    # Reply with the key required to open the WebSocket connection.
                    accept = base64.b64encode(
                        hashlib.sha1(
                            (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()
                        ).digest()
                    ).decode()
                    client.sendall(
                        (
                            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                            "Connection: Upgrade\r\nSec-WebSocket-Accept: " + accept + "\r\n\r\n"
                        ).encode()
                    )

                    # Retry every five seconds until CSDM replies or playback is detected.
                    next_send = 0
                    while not stop.is_set():
                        if not acknowledged.is_set() and time.monotonic() >= next_send:
                            client.sendall(frame)
                            next_send = time.monotonic() + 5

                        try:
                            data = client.recv(4096)
                        except socket.timeout:
                            continue
                        if not data:
                            break
                        acknowledged.set()
                        # Playback continues on its own; closing stops CSDM's idle polling.
                        try:
                            client.sendall(b"\x88\x00")
                        except OSError:
                            pass
                        server.close()
                        return
                except OSError:
                    continue

    # Let the caller launch CS2 while this thread waits for its connection.
    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield acknowledged
    finally:
        # Stop waiting for CSDM and close the server when rendering leaves this block.
        stop.set()
        thread.join(timeout=2)
        server.close()
