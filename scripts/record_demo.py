"""Record docs/media/demo.gif by driving the real Streamlit app in headless Chrome.

Everything in the GIF is a real run: the local LLM (Ollama), Neo4j, and the project 4 Containerlab lab.

1. Ask: "If the dc router fails, which business services go down?"  (tool agent)
2. Live incident: inject a link failure in the lab, collect the alarms it raises
3. Ask the copilot for the root cause; compare with the injected ground truth
4. Restore the network

    .venv/bin/python scripts/record_demo.py [--fault link-down --target core2-hq]

Needs: `uv pip install -e ".[demo]"`, Google Chrome, Neo4j (`make up`), Ollama, and the project 4 lab
(`make lab-up` there). The script restores the network even if a step fails.
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "media" / "demo.gif"
FRAMES = ROOT / "build" / "demo-frames"
QUESTION = "If the dc router fails, which business services go down?"
VIEW = {"width": 1360, "height": 900}
GIF_WIDTH = 1100
FONT = "/System/Library/Fonts/Helvetica.ttc"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_app(port: int) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "streamlit_app.py"), "--server.headless", "true",
         "--server.port", str(port), "--browser.gatherUsageStats", "false", "--theme.base", "light",
         "--client.toolbarMode", "viewer"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1).read() == b"ok":
                return proc
        except OSError:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("streamlit did not start")


class Recorder:
    def __init__(self, page: Page):
        self.page, self.frames = page, []  # (path, caption, seconds)

    def shot(self, caption: str, seconds: float = 1.2) -> None:
        path = FRAMES / f"{len(self.frames):03d}.png"
        self.page.screenshot(path=str(path))
        self.frames.append((path, caption, seconds))

    def wait_idle(self, caption: str, timeout_s: float = 240, every_s: float = 2.0) -> None:
        """Keep filming while Streamlit is running (spinner / running indicator), then one settled frame."""
        t0 = time.time()
        self.page.wait_for_timeout(600)
        while time.time() - t0 < timeout_s:
            busy = self.page.locator('[data-testid="stStatusWidget"], [data-testid="stSpinner"]').count()
            if not busy:
                break
            self.shot(caption, 0.6)
            self.page.wait_for_timeout(int(every_s * 1000))
        else:
            raise TimeoutError(caption)
        self.page.wait_for_timeout(800)


def click_button(page: Page, label: str) -> None:
    page.get_by_role("button", name=label, exact=True).click()


def select(page: Page, label: str, option: str) -> None:
    box = page.get_by_role("combobox", name=label)
    box.wait_for(state="visible", timeout=60_000)  # the Live tab checks the lab (docker ps) before rendering
    box.click()
    page.get_by_role("option", name=option, exact=True).click()
    page.wait_for_timeout(1200)


def caption_bar(img: Image.Image, text: str) -> Image.Image:
    bar_h = 56
    out = Image.new("RGB", (img.width, img.height + bar_h), (24, 28, 36))
    out.paste(img, (0, bar_h))
    draw = ImageDraw.Draw(out)
    draw.text((22, 15), text, fill=(240, 242, 246), font=ImageFont.truetype(FONT, 24))
    return out


def build_gif(frames: list[tuple[Path, str, float]]) -> None:
    images, durations = [], []
    for path, caption, seconds in frames:
        img = caption_bar(Image.open(path).convert("RGB"), caption)
        img = img.resize((GIF_WIDTH, round(img.height * GIF_WIDTH / img.width)), Image.LANCZOS)
        images.append(img.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        durations.append(int(seconds * 1000))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(OUT, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)
    print(f"wrote {OUT} ({len(images)} frames, {OUT.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fault", default="link-down")
    ap.add_argument("--target", default="core2-hq")
    args = ap.parse_args()

    from netkg import app_helpers as H
    from netkg import live

    if not live.lab_available():
        sys.exit("the project 4 lab is not running: `make lab-up` in project 4")
    live.restore_all()
    FRAMES.mkdir(parents=True, exist_ok=True)
    for old in FRAMES.glob("*.png"):
        old.unlink()

    port = free_port()
    app = start_app(port)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport=VIEW, device_scale_factor=1)
            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            page.get_by_role("tab", name="Ask the copilot").wait_for()
            rec = Recorder(page)
            page.wait_for_timeout(1500)
            rec.shot("Network knowledge-graph copilot: Neo4j graph + local LLM agent (qwen3.5:9b)", 2.5)

            # 1. what-if question
            step1 = "1 · Ask a what-if question: the agent calls the blast_radius tool on the graph"
            box = page.get_by_role("textbox", name="Question")
            box.fill(QUESTION)
            box.press("Tab")  # Streamlit commits a text area's value on blur
            page.get_by_role("button", name="Ask", exact=True).wait_for(state="visible")
            page.wait_for_function(
                "() => [...document.querySelectorAll('button')].some(b => b.innerText.trim() === 'Ask' && !b.disabled)")
            rec.shot(step1, 1.5)
            click_button(page, "Ask")
            rec.wait_idle(step1)
            trace = page.get_by_text("Tool trace", exact=False).first
            trace.click()  # open the expander so the tool call is visible
            page.wait_for_timeout(800)
            page.mouse.wheel(0, 300)
            page.wait_for_timeout(600)
            rec.shot("1 · Same 5 business services as Batfish ground truth, with the tool call shown", 4.5)

            # 2. live fault
            page.get_by_role("tab", name="Live incident").click()
            page.wait_for_timeout(1500)
            step2 = f"2 · Live incident: break the {args.target} link in the Containerlab network"
            select(page, "Fault kind", args.fault)
            select(page, "Target", args.target)
            rec.shot(step2, 2.0)
            click_button(page, "Inject fault")
            rec.wait_idle(step2)
            if page.get_by_role("button", name="Collect alarms", exact=True).count():
                click_button(page, "Collect alarms")
            rec.wait_idle("2 · Collecting alarms from the routers (interface and OSPF state, service probes)")
            page.mouse.wheel(0, 500)
            page.wait_for_timeout(600)
            rec.shot("2 · Alarms raised by the failure: interface-down and ospf-neighbor-down on both ends", 3.5)

            # 3. diagnosis
            step3 = "3 · Ask the copilot for the root cause: it calls correlate_alarms"
            click_button(page, "Ask the copilot")
            rec.wait_idle(step3)
            page.get_by_text("Injected ground truth").scroll_into_view_if_needed()
            page.wait_for_timeout(600)
            fault = live.Fault(**_active_fault())
            truth = H.expected_element(fault.kind, fault.target, fault.detail)
            matched = page.get_by_text("No match", exact=True).count() == 0 and \
                page.get_by_text("Match", exact=True).count() > 0
            if not matched:
                raise RuntimeError(f"the copilot's diagnosis did not match {truth}; not recording a failed demo")
            rec.shot(f"3 · Diagnosis matches the injected fault exactly: {truth}", 5.0)

            # 4. restore
            step4 = "4 · Restore the network (interfaces up, OSPF re-converges)"
            page.get_by_role("button", name="Restore network", exact=True).scroll_into_view_if_needed()
            click_button(page, "Restore network")
            rec.wait_idle(step4)
            page.mouse.wheel(0, -2000)
            page.wait_for_timeout(800)
            rec.shot("4 · Network restored: no active faults, every OSPF adjacency back to Full", 3.0)
            browser.close()
        build_gif(rec.frames)
    finally:
        app.terminate()
        live.restore_all()
        base = live.baseline()
        print(f"after restore: {len(base['ospf'])} OSPF interfaces Full, services ok: {all(base['services'].values())}")


def _active_fault() -> dict:
    """The fault the app injected, read from the live module's state file."""
    import json

    state = json.loads((ROOT / "build" / "live_faults.json").read_text())
    if len(state) != 1:
        raise RuntimeError(f"expected exactly one active fault, found {len(state)}")
    return {k: state[0][k] for k in ("kind", "target", "detail")}


if __name__ == "__main__":
    main()
