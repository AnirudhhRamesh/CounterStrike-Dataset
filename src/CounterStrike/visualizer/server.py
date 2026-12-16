"""Serve the round viewer on localhost."""

import gzip
import json
import logging
import re
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from mimetypes import guess_type
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import urlsplit
from uuid import uuid4

from visualizer.review import RoundReview

HERE = Path(__file__).parent
STATIC = {"": HERE / "index.html", "review.js": HERE / "review.js", "review.css": HERE / "review.css"}
STATIC.update({path.relative_to(HERE).as_posix(): path for path in (HERE / "hud").rglob("*") if path.is_file()})


def serve(dataset, port):
    """Start a local review server for one release directory."""
    review = RoundReview(dataset)

    # Keep browser caches separate for different releases served on the same port.
    version = uuid4().hex
    prefix = f"/data/{version}/"
    preview_locks = defaultdict(Lock)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            try:
                if path[1:] in STATIC:
                    file = STATIC[path[1:]]
                    self.reply(file.read_bytes(), guess_type(file.name)[0] or "application/octet-stream")
                elif path == "/catalog":
                    self.reply_json(dict(rounds=review.catalog, prefix=prefix))
                elif path.startswith(prefix):
                    self.data(path[len(prefix):])
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (IndexError, KeyError):
                self.send_error(404)
            except Exception:
                logging.exception("Failed to read %s", path)
                self.send_error(500, "Could not read release data. Check the viewer terminal.")

        def data(self, path):
            match = re.fullmatch(r"round/(\d+)", path)
            if match:
                self.reply_json(review.round(int(match[1])))
                return
            match = re.fullmatch(r"clip/(\d+)/(rgb|masked-rgb|audio|hud|wave|mask/(\d+))", path)
            if not match:
                self.send_error(404)
                return
            row, kind = review.rows[int(match[1])], match[2]
            if kind == "rgb":
                offset, size = row.members["rgb.mp4"]
                self.reply_video(row.shard, offset, size, f'"{version}-{row.Index}"')
            elif kind == "masked-rgb":
                path = Path(previews) / f"{row.Index}.mp4"
                with preview_locks[row.Index]:
                    if not path.exists():
                        pending = path.with_suffix(".tmp")
                        try:
                            review.write_masked_preview(row, pending)
                            pending.replace(path)
                        finally:
                            pending.unlink(missing_ok=True)
                self.reply_video(path, 0, path.stat().st_size, f'"{version}-{row.Index}-masked"')
            elif kind == "audio":
                body = review.reader.read_file(row.sample_key, "audio.flac")
                self.reply(body, "audio/flac", cache=True)
            elif kind == "hud":
                self.reply_json(review.hud(row))
            elif kind == "wave":
                self.reply_json(review.wave(row))
            else:
                body = review.mask_chunk(row, int(match[3]))
                self.reply(body, "application/octet-stream", cache=True, encoding="gzip")

        def reply_video(self, path, offset, size, etag):
            """Stream the requested bytes from an MP4 file or shard member."""
            first, last = 0, size - 1
            requested = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if self.headers.get("If-Range", etag) != etag:
                requested = None

            if requested:
                start, end = requested.groups()
                if start:
                    first = int(start)
                    # Share connections with the other POVs when a browser requests the remainder.
                    last = min(last, int(end) if end else first + 1024 * 1024 - 1)
                else:
                    first = max(0, size - int(end or 0))

                if first > last:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return

            with open(path, "rb") as source:
                source.seek(offset + first)
                self.send_response(206 if requested else 200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "private, max-age=86400, immutable")
                self.send_header("ETag", etag)
                remaining = last - first + 1
                self.send_header("Content-Length", str(remaining))
                if requested:
                    self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
                self.end_headers()
                while remaining:
                    buf = source.read(min(remaining, 256 * 1024))
                    if not buf:
                        raise OSError("Unexpected end of the video shard")
                    self.wfile.write(buf)
                    remaining -= len(buf)

        def reply_json(self, value):
            body = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
            if len(body) > 16384 and "gzip" in self.headers.get("Accept-Encoding", ""):
                self.reply(gzip.compress(body, compresslevel=1), "application/json", encoding="gzip")
            else:
                self.reply(body, "application/json")

        def reply(self, body, mime, cache=False, encoding=None):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            policy = "private, max-age=86400, immutable" if cache else "no-store"
            self.send_header("Cache-Control", policy)
            if encoding:
                self.send_header("Content-Encoding", encoding)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            if args and str(args[0]).startswith("GET ") and str(args[1]) in ("200", "206"):
                return
            super().log_message(fmt, *args)

    with TemporaryDirectory(prefix="counterstrike-previews-") as previews, ThreadingHTTPServer(("127.0.0.1", port), Handler) as http:
        address = f"http://127.0.0.1:{http.server_port}"
        print(f"Open {address}  ({len(review.catalog)} released rounds)", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
