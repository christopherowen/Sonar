"""Can a model work a computer through an engine: find things on a screen, and finish a task?

Screens are drawn here, with no display, browser or download: a window with labelled buttons and
fields in a small built-in font. Three parts:

- ``pointing``: one screenshot, one button to find; right when the point is inside the button.
  Every second screen is larger (2560 x 1440), where an engine that shrinks pictures misses;
- ``tasks``: a form worked through over up to eight screens with click, type and finish tools.
  Each action returns a new screenshot, so the pictures add up in one conversation;
- ``together``: several screenshots at once, for how many pictures an engine takes in a second.

A miss is a result, not a failed run. The same model should do the same everywhere, so a lower
count points at the engine's picture handling. An engine that refuses the first picture takes none:
the test ends there and says so.
"""

import argparse
import base64
import concurrent.futures
import json
import random
import re
import statistics
import struct
import threading
import time
import zlib

from . import chat, report

SCHEMA = "sonar-computer/1"
SCREEN, LARGE = (1920, 1080), (2560, 1440)
SEED = 20261224

# Minimal crisp 5x7 uppercase/digit bitmap font for rendering readable labels on synthetic desktop screenshots.
FONT_5X7 = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "A": (0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "B": (0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110),
    "C": (0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110),
    "D": (0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100),
    "E": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111),
    "F": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000),
    "G": (0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110),
    "H": (0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "I": (0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "J": (0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100),
    "K": (0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001),
    "L": (0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111),
    "M": (0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001),
    "N": (0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001),
    "O": (0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "P": (0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000),
    "Q": (0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101),
    "R": (0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001),
    "S": (0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110),
    "T": (0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "U": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "V": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100),
    "W": (0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001),
    "X": (0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001),
    "Y": (0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100),
    "Z": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111),
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111),
    "3": (0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110),
    "-": (0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000),
    ":": (0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000),
    ".": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100),
}

UI_BUTTON_LABELS = (
    "DEPLOY", "EXPORT", "SETTINGS", "REBUILD", "ARCHIVE", "APPROVE",
    "CANCEL", "REFRESH", "METRICS", "LOGS", "BILLING", "SECURITY",
)


COMPUTER_TOOLS = [
    chat.tool("click", "Click at pixel coordinates (x, y) on the 1920x1080 screen.",
         x={"type": "integer", "description": "Horizontal pixel coordinate (0..1919)."},
         y={"type": "integer", "description": "Vertical pixel coordinate (0..1079)."}),
    chat.tool("type_text", "Type text into the currently focused input field.",
         text={"type": "string", "description": "Exact text to enter."}),
    chat.tool("finish", "Finish the task and report the confirmation code shown on screen.",
         code={"type": "string", "description": "Confirmation code displayed after completing the workflow."}),
]


def _encode_png(width, height, rgb_buf):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    stride = width * 3
    rows = bytearray((stride + 1) * height)
    for y in range(height):
        dst = y * (stride + 1)
        rows[dst] = 0
        src = y * stride
        rows[dst + 1:dst + 1 + stride] = rgb_buf[src:src + stride]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows), 1)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _fill_rect(buf, width, height, x0, y0, x1, y1, color):
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    if x1 <= x0 or y1 <= y0:
        return
    row_bytes = bytes(color) * (x1 - x0)
    stride = width * 3
    for y in range(y0, y1):
        off = y * stride + x0 * 3
        buf[off:off + len(row_bytes)] = row_bytes


def _draw_text(buf, width, height, x, y, text, color, scale=3):
    cx = x
    for ch in text.upper():
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for ry, bits in enumerate(glyph):
            for rx in range(5):
                if bits & (1 << (4 - rx)):
                    _fill_rect(
                        buf, width, height,
                        cx + rx * scale, y + ry * scale,
                        cx + (rx + 1) * scale, y + (ry + 1) * scale,
                        color,
                    )
        cx += 6 * scale


def render_desktop_scene(width, height, widgets, banner="CONSOLE", status_text=""):
    """Render a deterministic desktop UI screenshot with crisp buttons, inputs, and status banner."""
    buf = bytearray(bytes((24, 28, 38)) * (width * height))
    # Top window chrome bar
    _fill_rect(buf, width, height, 0, 0, width, 72, (36, 44, 62))
    _draw_text(buf, width, height, 32, 22, banner, (235, 240, 250), scale=4)
    if status_text:
        _draw_text(buf, width, height, width - 520, 24, status_text, (130, 235, 175), scale=3)
    # Main app card
    _fill_rect(buf, width, height, 80, 110, width - 80, height - 80, (242, 245, 250))
    for w in widgets:
        x0, y0, x1, y1 = w["bbox"]
        fill = w.get("fill", (45, 98, 212))
        border = w.get("border", (20, 32, 56))
        fg = w.get("fg", (255, 255, 255))
        _fill_rect(buf, width, height, x0 - 3, y0 - 3, x1 + 3, y1 + 3, border)
        _fill_rect(buf, width, height, x0, y0, x1, y1, fill)
        _draw_text(buf, width, height, x0 + 22, y0 + max(14, (y1 - y0 - 21) // 2), w["label"], fg, scale=3)
    return _encode_png(width, height, buf)


def _make_grounding_case(rng, width, height, idx):
    labels = list(UI_BUTTON_LABELS)
    rng.shuffle(labels)
    chosen = labels[:6]
    cols, rows = 3, 2
    cell_w = (width - 280) // cols
    cell_h = (height - 280) // rows
    widgets = []
    palette = [
        (37, 99, 235), (16, 138, 86), (185, 62, 42),
        (118, 58, 198), (18, 128, 148), (178, 102, 18),
    ]
    for i, label in enumerate(chosen):
        c, r = i % cols, i // cols
        jx = rng.randint(15, max(20, cell_w - 300))
        jy = rng.randint(25, max(30, cell_h - 130))
        x0 = 140 + c * cell_w + jx
        y0 = 180 + r * cell_h + jy
        bw = max(210, len(label) * 18 + 54)
        bh = 76
        widgets.append({"label": label, "bbox": [x0, y0, x0 + bw, y0 + bh], "fill": palette[i % len(palette)]})
    target = rng.choice(widgets)
    img = render_desktop_scene(width, height, widgets, banner=f"WORKSPACE {idx + 1}")
    return {"id": f"ground-{idx + 1}", "target_label": target["label"], "bbox": target["bbox"],
            "widgets": widgets, "image_url": img}


def _parse_coords(text, width, height):
    """Extract (x, y) pixel coordinates from JSON, click(x, y), or grounding tokens."""
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    # Try JSON object first
    for m in re.finditer(r"\{[^{}]*\}", cleaned):
        try:
            obj = json.loads(m.group(0))
            if "x" in obj and "y" in obj:
                x, y = float(obj["x"]), float(obj["y"])
                if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                    return int(round(x * width)), int(round(y * height))
                return int(round(x)), int(round(y))
        except (ValueError, TypeError):
            pass
    # Try coordinate pair like (x, y), [x, y], or x=..., y=...
    m = re.search(r"(?:click\s*)?[\(\[]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\)\]]", cleaned, flags=re.I)
    if m:
        x, y = float(m.group(1)), float(m.group(2))
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            return int(round(x * width)), int(round(y * height))
        return int(round(x)), int(round(y))
    return None


def _in_bbox(pt, bbox):
    if pt is None:
        return False
    x, y = pt
    x0, y0, x1, y1 = bbox
    return x0 <= x <= x1 and y0 <= y <= y1


class Screen:
    """The form: a code field, some confirmation steps, a submit button and a code to read back."""

    STEPS = ("VERIFY", "AUDIT", "STAGE", "APPROVE")

    def __init__(self, rng: random.Random, number: int):
        self.number = number
        self.token, self.confirmation = f"TK{rng.randint(1000, 9999)}", f"OK-{rng.randint(1000, 9999)}"
        x, y = rng.randint(140, 320), rng.randint(200, 340)
        self.field = [x, y, x + 420, y + 76]
        x, y = rng.randint(760, 1140), rng.randint(460, 660)
        self.submit = [x, y, x + 260, y + 76]
        self.steps = []
        for i, label in enumerate(self.STEPS):
            x, y = 160 + (i % 2) * 520 + rng.randint(0, 60), 240 + (i // 2) * 180 + rng.randint(0, 40)
            self.steps.append((label, [x, y, x + 260, y + 76]))
        self.focused, self.typed, self.step, self.submitted, self.solved = False, "", 0, False, None

    def stepping(self) -> bool:
        return self.step < len(self.steps) and self.typed == self.token

    def picture(self) -> str:
        cancel = {"label": "CANCEL", "bbox": [160, 740, 420, 816], "fill": (185, 62, 42)}
        if self.stepping():
            label, box = self.steps[self.step]
            widgets = [{"label": f"STEP {self.step + 1}: {label}", "bbox": box, "fill": (118, 58, 198)}, cancel]
            status = f"STAGE {self.step + 1} OF {len(self.steps)}"
        else:
            widgets = [{"label": f"CODE: {self.typed}" if self.typed else "CODE INPUT", "bbox": self.field, "fill": (255, 255, 255),
                        "border": (37, 99, 235) if self.focused else (120, 130, 148), "fg": (20, 24, 34)},
                       {"label": "SUBMIT", "bbox": self.submit, "fill": (16, 138, 86)}, cancel]
            status = f"DONE {self.confirmation}" if self.submitted else "READY"
        return render_desktop_scene(*SCREEN, widgets, banner=f"TASK {self.number}", status_text=status)

    def goal(self) -> str:
        return (f"Complete this multi-step GUI workflow on the {SCREEN[0]}x{SCREEN[1]} screen using the tools:\n"
                f"1) Click the CODE INPUT box.\n2) Type the exact token {self.token}.\n"
                f"3) Click each purple STEP button shown in sequence ({len(self.steps)} confirmation screens).\n"
                "4) Click SUBMIT when it appears.\n"
                "5) Read the confirmation code shown in the top-right status bar after submitting and call finish(code).")

    def act(self, name: str, args: dict) -> str:
        """Carry out one tool call; what the tool answers."""
        if name == "click":
            point = (round(float(args["x"])), round(float(args["y"])))
            if self.stepping():
                label, box = self.steps[self.step]
                if _in_bbox(point, box):
                    self.step += 1
                    return f"Clicked {label} ({self.step}/{len(self.steps)})."
            elif _in_bbox(point, self.field):
                self.focused = True
                return "Clicked CODE INPUT (focused)."
            elif _in_bbox(point, self.submit):
                self.submitted = self.typed == self.token and self.step >= len(self.steps)
                return "Clicked SUBMIT. Status updated." if self.submitted else "Clicked SUBMIT, prerequisites incomplete."
            return f"Clicked ({point[0]}, {point[1]})."
        if name == "type_text":
            if not self.focused:
                return "No input focused."
            self.typed = str(args.get("text", "")).strip()
            return f"Typed '{self.typed}'."
        if name == "finish":
            self.solved = self.submitted and str(args.get("code", "")).strip().upper() == self.confirmation
            return "Recorded."
        raise ValueError(f"there is no tool called {name}")


class Computer:
    def __init__(self, base_url: str, model: str, *, max_tokens: int = 2048, max_turns: int = 12,
                 extra_body: dict | None = None, timeout: float = 900.0, log=lambda message: None):
        self.base_url, self.model, self.max_tokens, self.max_turns = base_url, model, max_tokens, max_turns
        self.extra_body, self.timeout, self.log = extra_body, timeout, log

    def ask(self, messages: list[dict], **changes) -> dict:
        return chat.post(self.base_url, chat.body(self.model, "", self.max_tokens, self.extra_body, messages=messages, **changes),
                         timeout=self.timeout)

    @staticmethod
    def picture(text: str, url: str) -> dict:
        return {"role": "user", "content": [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": url}}]}

    def point(self, case: dict, size: tuple[int, int]) -> dict:
        began, found, error = time.monotonic(), None, None
        try:
            answer = chat.reply(self.ask([self.picture(
                f"You are viewing a {size[0]}x{size[1]} desktop screenshot. Locate the button labeled \"{case['target_label']}\" and "
                "return its center pixel coordinates as JSON {\"x\": <int>, \"y\": <int>} with no other text.", case["image_url"])]))
            found = _parse_coords(answer["content"], *size)
        except chat.ChatError as problem:
            error = str(problem)[:300]
        return {"screen": list(size), "target": case["target_label"], "bbox": case["bbox"], "found": found and list(found),
                "right": _in_bbox(found, case["bbox"]), "seconds": round(time.monotonic() - began, 3), "error": error}

    def pointing(self, count: int) -> list[dict]:
        rng, rows = random.Random(SEED), []
        for index in range(count):
            size = LARGE if index % 2 else SCREEN
            rows.append(self.point(_make_grounding_case(rng, *size, index), size))
            self.log(f"sonar: computer pointing {index + 1}/{count}: {'right' if rows[-1]['right'] else rows[-1]['error'] or 'missed'}")
            if index == 0 and not chat.verdict(rows)["supported"]:
                break
        return rows

    def task(self, screen: Screen) -> dict:
        messages, actions, error = [self.picture(screen.goal(), screen.picture())], [], None
        began, turns = time.monotonic(), 0
        try:
            while turns < self.max_turns and screen.solved is None:
                turns += 1
                message = self.ask(messages, tools=COMPUTER_TOOLS)["choices"][0]["message"]
                messages.append(message)
                if not message.get("tool_calls"):
                    break
                answers, done = chat.carry_out(message, screen.act)
                messages += answers
                actions += done
                if screen.solved is None:
                    messages.append(self.picture("Updated screen after your action:", screen.picture()))
        except (chat.ChatError, KeyError, IndexError, TypeError) as problem:
            error = str(problem)[:300]
        return {"turns": turns, "actions": actions, "right": bool(screen.solved), "seconds": round(time.monotonic() - began, 3),
                "error": error}

    def tasks(self, count: int) -> list[dict]:
        rng, rows = random.Random(SEED + 900), []
        for index in range(count):
            rows.append(self.task(Screen(rng, index + 1)))
            self.log(f"sonar: computer task {index + 1}/{count}: "
                     + (rows[-1]["error"] or f"{'done' if rows[-1]['right'] else 'not done'} in {rows[-1]['turns']} turns"))
        return rows

    def together(self, count: int) -> dict:
        rng = random.Random(SEED + 1800)
        cases = [_make_grounding_case(rng, *SCREEN, index) for index in range(count)]
        gate = threading.Barrier(count)

        def one(case: dict) -> dict:
            gate.wait()
            return self.point(case, SCREEN)

        began = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
            rows = list(pool.map(one, cases))
        seconds = time.monotonic() - began
        self.log(f"sonar: computer: {count} pictures at once in {seconds:.1f} s, {sum(row['right'] for row in rows)} right")
        return {"seconds": round(seconds, 3), "pictures": rows}

    def run(self, pointing: int, tasks: int, together: int) -> dict:
        found = self.pointing(pointing)
        if not chat.verdict(found)["supported"]:
            self.log("sonar: computer: this server takes no pictures; the rest is left out")
            return {"pointing": found, "tasks": [], "together": {"seconds": 0, "pictures": []}}
        return {"pointing": found, "tasks": self.tasks(tasks), "together": self.together(together)}


def summarize(raw: dict) -> dict:
    out = {}
    for name, rows in (("pointing", raw["pointing"]), ("tasks", raw["tasks"]), ("together", raw["together"]["pictures"])):
        out[name] = {"right": sum(row["right"] for row in rows), "total": len(rows)}
    done = [row["seconds"] for row in raw["tasks"] if row["right"]]
    out["tasks"]["seconds"] = statistics.median(done) if done else None
    seen = raw["together"]["pictures"]
    out["together"]["pictures_per_s"] = len(seen) / raw["together"]["seconds"] if seen else None
    return out | chat.verdict([*raw["pointing"], *raw["tasks"], *raw["together"]["pictures"]])


def compare(base: dict, candidate: dict, *, tolerance_pct: float = 3.0) -> dict:
    a, b = base["summary"], candidate["summary"]
    return {"warnings": report.changed_workload(base, candidate), "rows": report.sampled_rows(
        [("pictures a second, together", [a["together"]["pictures_per_s"]], [b["together"]["pictures_per_s"]], True),
         ("seconds a finished task", [a["tasks"]["seconds"]], [b["tasks"]["seconds"]], False)], tolerance_pct),
        "note": report.changed_outcomes([(name, a[name]["right"], b[name]["right"]) for name in ("pointing", "tasks", "together")],
                                        "the same number right in every part")}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("url", help="base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--pointing", type=int, default=6, help="screenshots with one button to find")
    parser.add_argument("--tasks", type=int, default=4, help="forms to work through")
    parser.add_argument("--together", type=int, default=8, help="screenshots sent at once")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--extra-body", help="JSON merged into every request body")
    parser.add_argument("--model", help="model id (default: the server's first)")
    parser.add_argument("--label", help="name for tables")
    parser.add_argument("--output", help="write the result JSON here")
    parser.set_defaults(func=command)


def command(args: argparse.Namespace) -> int:
    from .__main__ import finish, model_id, progress, started  # the command line imports this module
    began, clock = started(), time.monotonic()
    extra = json.loads(args.extra_body) if args.extra_body else {}
    workload = {key: getattr(args, key) for key in ("pointing", "tasks", "together", "max_tokens", "max_turns")}
    model = args.model or model_id(args.url)
    computer = Computer(args.url, model, max_tokens=args.max_tokens, max_turns=args.max_turns, extra_body=extra, log=progress)
    raw = computer.run(args.pointing, args.tasks, args.together)
    summary = summarize(raw)
    finish(args, SCHEMA, began, model, workload | {"extra_body": extra},
           {"summary": summary, **raw, "seconds": round(time.monotonic() - clock, 1)}, summary)
    return 1 if summary["failed"] else 0
