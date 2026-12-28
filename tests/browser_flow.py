"""Exercise the live application in an isolated Chrome profile using local test media."""

import argparse
import json
import socket
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import uvicorn
from playwright.sync_api import sync_playwright, expect
from service.app import app
from service.media import encoder


def exercise(page, tmp):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))

    def el(name):
        return page.locator("#" + name)

    expect(el("health")).to_have_text("Model ready")
    expect(el("run")).to_be_disabled()
    image = Path("data/processed/images/kope71-01-00017650-00017825_00017815L.jpg")
    expected = json.loads(Path("reports/phase5/onnx/predictions.json").read_text())[
        image.stem
    ]
    with page.expect_file_chooser() as fc:
        el("browse").click()
    fc.value.set_files(image)
    expect(el("run")).to_be_enabled()
    el("run").click()
    expect(el("actions")).to_be_visible(timeout=15000)
    expect(el("count")).to_have_text(str(sum(p[4] >= 0.25 for p in expected)))
    el("jsonTab").click()
    boxes = json.loads(el("json").inner_text())
    assert abs(boxes[0]["score"] - expected[0][4]) < 1e-5
    el("tableTab").click()
    el("original").click()
    expect(el("original")).to_have_attribute("aria-pressed", "true")
    el("marked").click()
    expect(el("screen").locator("img")).to_have_attribute(
        "alt", "Annotated detection result"
    )

    def download(name, filename):
        with page.expect_download() as d:
            el(name).click()
        d.value.save_as(tmp / filename)
        return tmp / filename

    assert json.loads(download("jsonDownload", "out.json").read_text()) == boxes
    assert cv2.imread(str(download("mediaDownload", "out.jpg"))).shape == (958, 1278, 3)
    page.screenshot(path="reports/phase7/results.png", full_page=True)
    el("confidence").press("End")
    expect(el("percent")).to_have_text("100%")
    expect(el("summary")).to_contain_text("25%")
    el("run").click()
    expect(el("none")).to_be_visible(timeout=10000)
    expect(el("summary")).to_contain_text("100%")
    el("clear").click()
    el("file").set_input_files(
        dict(name="bad.txt", mimeType="text/plain", buffer=b"bad")
    )
    expect(el("message")).to_be_visible()
    el("confidence").press("Home")
    clip = tmp / "clip.mp4"
    with encoder(clip, 640, 480, 4) as writer:
        for n in (17809, 17812, 17815, 17812):
            frame = cv2.imread(
                str(image.with_name(image.name.replace("17815L", str(n) + "L")))
            )
            writer.write(cv2.resize(frame, (640, 480)).tobytes())
    el("file").set_input_files(clip)
    el("run").click()
    expect(el("framebar")).to_be_visible(timeout=20000)
    expect(el("frameNo")).to_have_text("1 / 4")
    el("frame").press("End")
    expect(el("frameNo")).to_have_text("4 / 4")
    el("jsonTab").click()
    assert json.loads(el("json").inner_text())["frame"] == 3
    data = json.loads(download("jsonDownload", "clip.json").read_text())
    assert len(data["frames"]) == 4
    out = download("mediaDownload", "out.mp4")
    cap = cv2.VideoCapture(str(out))
    assert sum(cap.read()[0] for _ in range(5)) == 4
    cap.release()
    el("tableTab").click()
    page.set_viewport_size({"width": 390, "height": 844})
    page.screenshot(path="reports/phase7/video_mobile.png", full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    el("clear").click()
    long_clip = tmp / "long.mp4"
    with encoder(long_clip, 320, 240, 1) as writer:
        for i in range(21):
            writer.write(cv2.resize(frame, (320, 240)).tobytes())
    el("file").set_input_files(long_clip)
    expect(el("message")).to_contain_text("20 seconds")
    expect(el("run")).to_be_disabled()
    assert not errors, errors
    print(
        "PASS: real image and video, threshold, empty results, frame navigation, comparisons, downloads and invalid files."
    )


def run_browser(port):
    url = f"http://127.0.0.1:{port}/"
    print(f"Testing {url}", flush=True)
    with sync_playwright() as p, TemporaryDirectory() as tmp:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1360, "height": 940})
        page.goto(url)
        exercise(page, Path(tmp))
        browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port",
        type=int,
        help="Use an existing loopback service on this port without starting a test server.",
    )
    args = parser.parse_args()
    if args.port is not None:
        if not 1 <= args.port <= 65535:
            parser.error("Invalid port")
        run_browser(args.port)
        return
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
    worker = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, daemon=True
    )
    worker.start()
    try:
        for _ in range(300):
            if server.started:
                break
            time.sleep(0.1)
        assert server.started
        run_browser(sock.getsockname()[1])
    finally:
        server.should_exit = True
        worker.join(10)


if __name__ == "__main__":
    main()
