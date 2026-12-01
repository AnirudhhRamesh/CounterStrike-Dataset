"""Render the website's HUD for recorded sample frames."""

import io
import math
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

import av
import numpy as np


def _record(fields, at):
    """Convert the frame's tensor fields into values for the browser."""
    record = {}
    for name, values in fields.items():
        value = values[at].tolist()
        record[name] = None if isinstance(value, float) and not math.isfinite(value) else value
    return record


def _render_hud(page, sample, frame, width, height):
    grouped = "valid_frames" in sample
    views = []
    for view in range(10 if grouped else 1):
        at = (view, frame) if grouped else frame
        if grouped and not sample["valid_frames"][at]:
            views.append(None)
            continue
        action = _record(sample.get("actions", {}), at)
        if "buttons" in action:
            action["buttons"] = sum(1 << bit for bit, down in enumerate(action["buttons"]) if down)
        state = _record(sample.get("states", {}), at)
        state["tick"] = int(sample["ticks"][frame])
        pov = int(sample["pov_ids"][view]) if grouped else sample.get("pov_idx")
        team = sample["team_sides"][view] if grouped else sample.get("team_side")
        views.append(dict(action=action, state=state, pov=pov, team=team))
    encoded = page.evaluate("window.renderSampleHUD", dict(
        views=views, width=width, height=height, columns=5 if grouped else 1,
        mapName=sample.get("map"), round=sample.get("round_idx"),
        showActions="actions" in sample, showState="states" in sample,
    ))
    with av.open(io.BytesIO(b64decode(encoded)), format="png_pipe") as image:
        return next(image.decode(video=0)).to_ndarray(format="rgba")


@contextmanager
def sample_hud(sample):
    """Keep one headless browser open for a preview or video export."""
    if "actions" not in sample and "states" not in sample:
        yield None
        return
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError("Install Playwright and its Chromium browser to render the website HUD") from exc

    def start():
        with ExitStack() as resources:
            playwright = resources.enter_context(sync_playwright())
            browser = playwright.chromium.launch(args=["--allow-file-access-from-files"])
            resources.callback(browser.close)
            page = browser.new_page()
            page.goto((Path(__file__).parent / "hud/sample.html").resolve().as_uri())
            page.wait_for_function("typeof window.renderSampleHUD === 'function'")
            return resources.pop_all(), page

    # Playwright's synchronous API needs its own thread in a Jupyter kernel.
    with ThreadPoolExecutor(max_workers=1) as thread:
        resources, page = thread.submit(start).result()
        try:
            yield lambda window, frame, width, height: thread.submit(_render_hud, page, window, frame, width, height).result()
        finally:
            thread.submit(resources.close).result()


def blend_hud(rgb, overlay):
    """Composite the browser's transparent HUD over an RGB image."""
    alpha = overlay[..., 3:4].astype(np.uint16)
    return ((rgb.astype(np.uint16) * (255 - alpha) + overlay[..., :3].astype(np.uint16) * alpha + 127) // 255).astype(np.uint8)
