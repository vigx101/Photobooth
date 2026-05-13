r"""
  ___  _   _  __  ___  ___    ___  ___  ___  ___  ___
 | o \| |_| |/ / | __||_  )  | o )/ o \/ o \|_ _||   |
 |  _/|  _  |\ \ | _|  / /   | o \\ _// _/ | |  | o |
 |_|  |_| |_|/_/ |___||___|  |___//_/  /_/  |_|  |___/

  hand-drawn . 3-shot . old school . sqlite
"""

import cv2
import sqlite3
import os
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
from datetime import datetime
import random
import math

# ──────────────────────────────────────────────────────────────────────────────
#  PATHS
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
CAPTURE_DIR = os.path.join(BASE_DIR, "captures")
STRIPS_DIR  = os.path.join(BASE_DIR, "PHOTOBOOTH")   # final strips saved here
DB_PATH     = os.path.join(BASE_DIR, "photobooth.db")
for _d in (CAPTURE_DIR, STRIPS_DIR):
    os.makedirs(_d, exist_ok=True)

CAM_W, CAM_H   = 640, 480
COUNTDOWN_SECS = 3
INTER_DELAY    = 1.2

# ──────────────────────────────────────────────────────────────────────────────
#  PALETTE
# ──────────────────────────────────────────────────────────────────────────────
PAPER  = (232, 222, 196)
INK    = ( 28,  18,   8)
INKL   = ( 68,  48,  28)
ACCENT = (180,  60,  40)

PAPER_CV  = (196, 222, 232)   # BGR
INK_CV    = (  8,  18,  28)
INKL_CV   = ( 28,  48,  68)
ACCENT_CV = ( 40,  60, 180)

FILTERS = ["none", "sepia", "grainy", "washed", "noir"]


# ──────────────────────────────────────────────────────────────────────────────
#  FONT
# ──────────────────────────────────────────────────────────────────────────────
def load_font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


# ──────────────────────────────────────────────────────────────────────────────
#  DATABASE
# ──────────────────────────────────────────────────────────────────────────────
def init_db():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at   TEXT NOT NULL,
            strip_path   TEXT NOT NULL,
            photo1_path  TEXT,
            photo2_path  TEXT,
            photo3_path  TEXT,
            filter_name  TEXT DEFAULT 'none',
            deleted      INTEGER DEFAULT 0
        )
    """)
    con.commit()
    return con


def db_save(con, strip_path, photos, filter_name="none"):
    cur = con.cursor()
    cur.execute("""
        INSERT INTO sessions
            (created_at, strip_path, photo1_path, photo2_path, photo3_path, filter_name)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        strip_path,
        photos[0] if len(photos) > 0 else None,
        photos[1] if len(photos) > 1 else None,
        photos[2] if len(photos) > 2 else None,
        filter_name,
    ))
    con.commit()
    return cur.lastrowid


def db_delete(con, session_id):
    cur = con.cursor()
    cur.execute(
        "SELECT strip_path, photo1_path, photo2_path, photo3_path FROM sessions WHERE id=?",
        (session_id,)
    )
    row = cur.fetchone()
    if row:
        for path in row:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
    cur.execute("UPDATE sessions SET deleted=1 WHERE id=?", (session_id,))
    con.commit()


def db_update_filter(con, session_id, filter_name, new_strip_path):
    cur = con.cursor()
    cur.execute(
        "UPDATE sessions SET filter_name=?, strip_path=? WHERE id=?",
        (filter_name, new_strip_path, session_id)
    )
    con.commit()


def db_list(con, limit=50):
    cur = con.cursor()
    cur.execute("""
        SELECT id, created_at, strip_path, filter_name
        FROM sessions WHERE deleted=0
        ORDER BY id DESC LIMIT ?
    """, (limit,))
    return cur.fetchall()


# ──────────────────────────────────────────────────────────────────────────────
#  FILTERS
# ──────────────────────────────────────────────────────────────────────────────
def apply_filter(frame_bgr, filter_name):
    if filter_name == "none":
        return frame_bgr
    img = frame_bgr.copy()
    if filter_name == "sepia":
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sepia = np.zeros_like(img)
        sepia[:, :, 0] = np.clip(gray * 0.65, 0, 255)
        sepia[:, :, 1] = np.clip(gray * 0.85, 0, 255)
        sepia[:, :, 2] = np.clip(gray * 1.05, 0, 255)
        return sepia.astype(np.uint8)
    elif filter_name == "grainy":
        noise = np.random.randint(-28, 28, img.shape, dtype=np.int16)
        return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    elif filter_name == "washed":
        return cv2.convertScaleAbs(img, alpha=0.72, beta=44)
    elif filter_name == "noir":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return img


# ──────────────────────────────────────────────────────────────────────────────
#  PIL DOODLE HELPERS  (strip builder)
# ──────────────────────────────────────────────────────────────────────────────
def wline(draw, x1, y1, x2, y2, color, width=2, wobble=3, rng=None):
    rng = rng or random
    dist  = math.hypot(x2 - x1, y2 - y1)
    steps = max(int(dist / 6), 3)
    pts   = []
    for i in range(steps + 1):
        t  = i / steps
        px = x1 + (x2 - x1) * t + rng.uniform(-wobble, wobble)
        py = y1 + (y2 - y1) * t + rng.uniform(-wobble, wobble)
        pts.append((px, py))
    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=color, width=width)


def wrect(draw, x1, y1, x2, y2, color, width=2, wobble=3, rng=None):
    wline(draw, x1, y1, x2, y1, color, width, wobble, rng)
    wline(draw, x2, y1, x2, y2, color, width, wobble, rng)
    wline(draw, x2, y2, x1, y2, color, width, wobble, rng)
    wline(draw, x1, y2, x1, y1, color, width, wobble, rng)


def corner_mark(draw, x, y, size=18, color=INK, fx=False, fy=False, rng=None):
    rng = rng or random
    sx  = -1 if fx else 1
    sy  = -1 if fy else 1
    wline(draw, x, y, x + sx * size,    y,             color, 2, 1, rng)
    wline(draw, x, y, x,               y + sy * size,  color, 2, 1, rng)
    wline(draw, x + sx * 4, y + sy * 4, x + sx * 12,   y + sy * 4,  color, 1, 1, rng)
    wline(draw, x + sx * 4, y + sy * 4, x + sx * 4,    y + sy * 12, color, 1, 1, rng)


def tiny_star(draw, cx, cy, size=6, color=INK, rng=None):
    rng = rng or random
    for ang in range(0, 360, 60):
        rad = math.radians(ang + rng.uniform(-8, 8))
        ex  = cx + math.cos(rad) * (size + rng.uniform(-1, 1))
        ey  = cy + math.sin(rad) * (size + rng.uniform(-1, 1))
        draw.line([(cx, cy), (ex, ey)], fill=color, width=1)


def paper_grain(img, strength=5):
    arr   = np.array(img).astype(np.int16)
    np.random.seed(42)
    noise = np.random.randint(-strength, strength, arr.shape, dtype=np.int16)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))


# ──────────────────────────────────────────────────────────────────────────────
#  STRIP BUILDER  →  JPEG  (classic white-border photobooth layout)
# ──────────────────────────────────────────────────────────────────────────────
def make_strip(frames_bgr, session_id, filter_name="none"):
    rng = random.Random(session_id * 17 + 3)

    # ── Real photobooth proportions ──────────────────────────────
    # Classic strip: narrow width, 3 photos stacked with white borders
    PHOTO_W = 400
    PHOTO_H = 300
    BORDER  = 24           # white gap on all sides and between photos
    HDR_H   = 72
    FTR_H   = 52

    sw = BORDER * 2 + PHOTO_W
    sh = HDR_H + BORDER + (PHOTO_H + BORDER) * 3 + FTR_H

    # Pure white canvas — authentic real-photobooth look
    strip = Image.new("RGB", (sw, sh), (255, 255, 255))
    draw  = ImageDraw.Draw(strip)

    f_title = load_font(20, bold=True)
    f_sub   = load_font(10)
    f_sm    = load_font(10)
    f_med   = load_font(12, bold=True)
    cx      = sw // 2

    # ── Header (doodled title on white) ──────────────────────────
    draw.text((cx, 10), "[ PHOTO  BOOTH ]", font=f_title, fill=INK, anchor="mt")

    dw = 80
    wline(draw, cx - dw,     34, cx + dw,     34, INK,  1, 2, rng)
    wline(draw, cx - dw + 8, 37, cx + dw - 8, 37, INKL, 1, 1, rng)

    draw.text((cx, 44), datetime.now().strftime("%d  %b  %Y"),
              font=f_sub, fill=INKL, anchor="mt")

    tiny_star(draw, 14,       20, 5, INKL, rng)
    tiny_star(draw, sw - 14,  20, 5, INKL, rng)
    tiny_star(draw, 26,       50, 4, INKL, rng)
    tiny_star(draw, sw - 26,  50, 4, INKL, rng)

    wline(draw, BORDER, HDR_H - 4, sw - BORDER, HDR_H - 4, INK, 2, 2, rng)

    # ── Photos — white border shows between each naturally ────────
    for i, frame in enumerate(frames_bgr):
        filtered = apply_filter(frame, filter_name)
        rgb      = cv2.cvtColor(filtered, cv2.COLOR_BGR2RGB)
        photo    = Image.fromarray(rgb).resize((PHOTO_W, PHOTO_H), Image.LANCZOS)

        px = BORDER
        py = HDR_H + BORDER + i * (PHOTO_H + BORDER)

        strip.paste(photo, (px, py))

        # very subtle 1px doodle border around each photo
        wrect(draw, px - 1, py - 1, px + PHOTO_W + 1, py + PHOTO_H + 1,
              (200, 200, 200), 1, 1, rng)

    # ── Footer ───────────────────────────────────────────────────
    fy = sh - FTR_H + 6
    wline(draw, BORDER, fy, sw - BORDER, fy, INK, 1, 2, rng)

    stamp_x = cx + rng.randint(-3, 3)
    draw.text((stamp_x, fy + 14), f"no. {session_id:04d}",
              font=f_med, fill=ACCENT, anchor="mt")

    label = f"[ {filter_name.upper()} ]" if filter_name != "none" else "* * *"
    draw.text((cx, fy + 30), label, font=f_sm, fill=INKL, anchor="mt")

    corner_mark(draw, BORDER - 2,      fy + 4, 10, INKL, False, False, rng)
    corner_mark(draw, sw - BORDER + 2, fy + 4, 10, INKL, True,  False, rng)

    # ── Save as JPEG ─────────────────────────────────────────────
    ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"strip_{ts}_{session_id:04d}.jpg"
    fpath = os.path.join(STRIPS_DIR, fname)
    strip.save(fpath, format="JPEG", quality=95, optimize=True)
    return strip, fpath

def cv_wline(img, x1, y1, x2, y2, color, thick=2, wobble=3):
    dist  = math.hypot(x2 - x1, y2 - y1)
    steps = max(int(dist / 10), 2)
    pts   = []
    for i in range(steps + 1):
        t  = i / steps
        px = int(x1 + (x2 - x1) * t + random.uniform(-wobble, wobble))
        py = int(y1 + (y2 - y1) * t + random.uniform(-wobble, wobble))
        pts.append((px, py))
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i + 1], color, thick, cv2.LINE_AA)


def cv_wrect(img, x1, y1, x2, y2, color, thick=2, wobble=3):
    cv_wline(img, x1, y1, x2, y1, color, thick, wobble)
    cv_wline(img, x2, y1, x2, y2, color, thick, wobble)
    cv_wline(img, x2, y2, x1, y2, color, thick, wobble)
    cv_wline(img, x1, y2, x1, y1, color, thick, wobble)


def paper_bar(w, h):
    bar   = np.full((h, w, 3), PAPER_CV, dtype=np.uint8)
    noise = np.random.randint(-6, 6, bar.shape, dtype=np.int16)
    return np.clip(bar.astype(np.int16) + noise, 0, 255).astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────────────
#  SCREEN COMPOSERS
# ──────────────────────────────────────────────────────────────────────────────
def compose_idle(frame, filter_name):
    h, w = frame.shape[:2]
    out  = apply_filter(frame.copy(), filter_name)

    # vignette
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, (w // 2, h // 2), (w // 2 - 10, h // 2 - 10), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (61, 61), 0)
    for c in range(3):
        out[:, :, c] = (out[:, :, c] * (0.5 + 0.5 * mask)).astype(np.uint8)

    BAR = 46
    # top bar
    top = paper_bar(w, BAR)
    cv_wline(top, 0, BAR - 3, w, BAR - 3, INK_CV, 2, 2)
    cv2.putText(top, "[ PHOTO  BOOTH ]", (w // 2 - 105, 30),
                cv2.FONT_HERSHEY_PLAIN, 1.8, INK_CV, 2, cv2.LINE_AA)
    out[:BAR] = top

    # bottom bar
    bot = paper_bar(w, BAR)
    cv_wline(bot, 0, 2, w, 2, INK_CV, 2, 2)
    # shot dots
    for i in range(3):
        cx_d = w // 2 - 28 + i * 28
        cv2.circle(bot, (cx_d, 18), 7, INK_CV, 1, cv2.LINE_AA)
    hint = "[SPACE] shoot   [F] filter:" + filter_name + "   [G] gallery   [Q] quit"
    cv2.putText(bot, hint, (w // 2 - 195, 38),
                cv2.FONT_HERSHEY_PLAIN, 0.85, INKL_CV, 1, cv2.LINE_AA)
    out[h - BAR:] = bot

    cv_wrect(out, 26, BAR + 5, w - 26, h - BAR - 5, INK_CV, 2, 3)
    return out


def compose_countdown(frame, count_val, shot_num, filter_name):
    h, w = frame.shape[:2]
    out  = apply_filter(frame.copy(), filter_name)
    dark = np.zeros_like(out)
    cv2.addWeighted(out, 0.65, dark, 0.35, 0, out)

    cv2.circle(out, (w // 2, h // 2), 66, PAPER_CV, -1)
    cv2.circle(out, (w // 2, h // 2), 66, INK_CV, 3, cv2.LINE_AA)
    cv2.circle(out, (w // 2, h // 2), 60, INK_CV, 1, cv2.LINE_AA)

    num_str = str(count_val) if isinstance(count_val, int) else "..."
    font    = cv2.FONT_HERSHEY_PLAIN
    scale   = 5.0 if isinstance(count_val, int) else 2.0
    thick   = 7
    (tw, th), _ = cv2.getTextSize(num_str, font, scale, thick)
    tx = w // 2 - tw // 2
    ty = h // 2 + th // 2 - 4
    cv2.putText(out, num_str, (tx + 2, ty + 2), font, scale, (100, 70, 40), thick + 4, cv2.LINE_AA)
    cv2.putText(out, num_str, (tx, ty),         font, scale, INK_CV,        thick,     cv2.LINE_AA)
    cv2.putText(out, f"shot  {shot_num} / 3",
                (w // 2 - 44, h // 2 + 90),
                cv2.FONT_HERSHEY_PLAIN, 1.0, PAPER_CV, 1, cv2.LINE_AA)

    BAR = 42
    top = paper_bar(w, BAR)
    cv_wline(top, 0, BAR - 3, w, BAR - 3, INK_CV, 2, 2)
    cv2.putText(top, "[ PHOTO  BOOTH ]", (w // 2 - 105, 28),
                cv2.FONT_HERSHEY_PLAIN, 1.8, INK_CV, 2, cv2.LINE_AA)
    out[:BAR] = top
    return out


def compose_flash():
    return np.full((CAM_H, CAM_W, 3), 255, dtype=np.uint8)


def compose_developing():
    out   = paper_bar(CAM_W, CAM_H)
    noise = np.random.randint(-8, 8, out.shape, dtype=np.int16)
    out   = np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv_wrect(out, 30, 30, CAM_W - 30, CAM_H - 30, INK_CV, 2, 4)
    cv_wrect(out, 35, 35, CAM_W - 35, CAM_H - 35, INK_CV, 1, 2)
    cv2.putText(out, "~ developing ~",
                (CAM_W // 2 - 88, CAM_H // 2 - 10),
                cv2.FONT_HERSHEY_PLAIN, 1.8, INK_CV, 2, cv2.LINE_AA)
    cv2.putText(out, "please  wait ...",
                (CAM_W // 2 - 85, CAM_H // 2 + 28),
                cv2.FONT_HERSHEY_PLAIN, 1.1, INKL_CV, 1, cv2.LINE_AA)
    return out


def compose_review(strip_pil, session_id, filter_name):
    PANEL = 270
    TH    = CAM_H + 50
    scale = (TH - 16) / strip_pil.height
    tw    = int(strip_pil.width * scale)
    thumb = strip_pil.resize((tw, TH - 16), Image.LANCZOS)
    s_cv  = cv2.cvtColor(np.array(thumb.convert("RGB")), cv2.COLOR_RGB2BGR)

    TW_total = tw + PANEL + 16
    canvas   = paper_bar(TW_total, TH)
    noise    = np.random.randint(-5, 5, canvas.shape, dtype=np.int16)
    canvas   = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # strip
    canvas[8:8 + s_cv.shape[0], 8:8 + tw] = s_cv
    cv_wrect(canvas, 6, 6, tw + 10, TH - 6, INK_CV, 2, 3)

    # panel
    rx = tw + 16
    cv_wrect(canvas, rx - 3, 8, TW_total - 6, TH - 6, INK_CV, 2, 3)

    cx = rx + PANEL // 2
    cv2.putText(canvas, "[ REVIEW ]", (cx - 56, 36),
                cv2.FONT_HERSHEY_PLAIN, 1.5, INK_CV, 2, cv2.LINE_AA)
    cv_wline(canvas, rx, 44, TW_total - 8, 44, INK_CV, 1, 2)

    cv2.putText(canvas, f"session  #{session_id:04d}", (rx + 10, 64),
                cv2.FONT_HERSHEY_PLAIN, 1.0, INKL_CV, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"filter:  {filter_name}", (rx + 10, 82),
                cv2.FONT_HERSHEY_PLAIN, 1.0, INKL_CV, 1, cv2.LINE_AA)
    cv_wline(canvas, rx + 10, 92, TW_total - 14, 92, INKL_CV, 1, 2)

    btns = [("[D] delete", ACCENT_CV), ("[E] edit filter", INK_CV),
            ("[N] new session", INK_CV), ("[Q] quit", INKL_CV)]
    by   = 108
    for label, col in btns:
        bx = rx + 14
        bw = PANEL - 30
        cv_wrect(canvas, bx, by, bx + bw, by + 32, INK_CV, 1, 2)
        cv2.putText(canvas, label, (bx + 10, by + 22),
                    cv2.FONT_HERSHEY_PLAIN, 1.0, col, 1, cv2.LINE_AA)
        by += 44

    return canvas


def compose_gallery(sessions, selected_idx=0, scroll_off=0):
    W, H = 820, 560
    canvas = paper_bar(W, H)
    noise  = np.random.randint(-5, 5, canvas.shape, dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    cv_wrect(canvas, 6, 6, W - 6, H - 6, INK_CV, 3, 4)
    cv_wrect(canvas, 10, 10, W - 10, H - 10, INK_CV, 1, 2)
    cv2.putText(canvas, "[ GALLERY ]", (W // 2 - 72, 42),
                cv2.FONT_HERSHEY_PLAIN, 2.0, INK_CV, 2, cv2.LINE_AA)
    cv_wline(canvas, 20, 52, W - 20, 52, INK_CV, 2, 3)

    if not sessions:
        cv2.putText(canvas, "no  sessions  yet.",
                    (W // 2 - 90, H // 2),
                    cv2.FONT_HERSHEY_PLAIN, 1.4, INKL_CV, 1, cv2.LINE_AA)
    else:
        row_h = 46
        vis   = (H - 100) // row_h
        start = max(0, min(scroll_off, len(sessions) - vis))
        for i, sess in enumerate(sessions[start:start + vis]):
            sid, created, path, flt = sess
            ry     = 62 + i * row_h
            is_sel = (i + start) == selected_idx
            if is_sel:
                cv2.rectangle(canvas, (18, ry - 4), (W - 18, ry + row_h - 8), INK_CV, -1)
            fg  = PAPER_CV if is_sel else INK_CV
            fg2 = PAPER_CV if is_sel else INKL_CV
            pfx = "> " if is_sel else "  "
            date_s = created[:16].replace("T", "  ")
            name   = os.path.basename(path)[:28] if path else "???"
            cv2.putText(canvas, f"{pfx}#{sid:04d}  {date_s}  |  {name}",
                        (28, ry + 20), cv2.FONT_HERSHEY_PLAIN, 0.9, fg, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"   filter: {flt}",
                        (28, ry + 36), cv2.FONT_HERSHEY_PLAIN, 0.85, fg2, 1, cv2.LINE_AA)

    cv_wline(canvas, 20, H - 44, W - 20, H - 44, INK_CV, 1, 2)
    cv2.putText(canvas,
                "[UP/DOWN] scroll   [X] delete   [B] back   [Q] quit",
                (W // 2 - 204, H - 18),
                cv2.FONT_HERSHEY_PLAIN, 0.9, INKL_CV, 1, cv2.LINE_AA)
    return canvas


def compose_edit(frame, filter_idx):
    fn  = FILTERS[filter_idx]
    out = apply_filter(frame.copy(), fn)
    h, w = out.shape[:2]

    BAR = 46
    top = paper_bar(w, BAR)
    cv_wline(top, 0, BAR - 3, w, BAR - 3, INK_CV, 2, 2)
    cv2.putText(top, f"[ EDIT ]   filter: {fn}",
                (w // 2 - 120, 30), cv2.FONT_HERSHEY_PLAIN, 1.5, INK_CV, 2, cv2.LINE_AA)
    out[:BAR] = top

    bot = paper_bar(w, BAR)
    cv_wline(bot, 0, 2, w, 2, INK_CV, 2, 2)
    cv2.putText(bot,
                "[LEFT/RIGHT] cycle   [ENTER] apply   [ESC] cancel",
                (w // 2 - 192, 30),
                cv2.FONT_HERSHEY_PLAIN, 0.95, INKL_CV, 1, cv2.LINE_AA)
    # filter dots
    for fi, fn2 in enumerate(FILTERS):
        cx_d = w // 2 - (len(FILTERS) // 2) * 26 + fi * 26
        if fi == filter_idx:
            cv2.circle(bot, (cx_d, 16), 7, INK_CV, -1)
        else:
            cv2.circle(bot, (cx_d, 16), 7, INK_CV, 1)
    out[h - BAR:] = bot
    return out


# ──────────────────────────────────────────────────────────────────────────────
#  MAIN  LOOP
# ──────────────────────────────────────────────────────────────────────────────
def run_booth():
    con = init_db()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  [!] no camera found.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    WIN = "photobooth"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    state        = "idle"
    filter_idx   = 0
    photo_frames = []
    countdown_t  = flash_t = delay_t = None
    session_id   = 0
    strip_img    = None
    gallery_idx  = gallery_off = 0
    edit_filter  = 0
    edit_sid     = None

    print("\n  PHOTO BOOTH  —  ready")
    print("  SPACE: shoot   F: filter   G: gallery   Q: quit\n")

    while True:
        ret, raw = cap.read()
        if not ret:
            continue
        raw = cv2.flip(raw, 1)
        key = cv2.waitKey(16) & 0xFF

        # ── IDLE ─────────────────────────────────────────────────
        if state == "idle":
            cv2.imshow(WIN, compose_idle(raw, FILTERS[filter_idx]))
            if key == ord(' '):
                photo_frames = []
                state        = "countdown"
                countdown_t  = time.time()
            elif key in (ord('f'), ord('F')):
                filter_idx = (filter_idx + 1) % len(FILTERS)
            elif key in (ord('g'), ord('G')):
                state = "gallery"
                gallery_idx = gallery_off = 0
            elif key in (ord('q'), ord('Q'), 27):
                break

        # ── COUNTDOWN ────────────────────────────────────────────
        elif state == "countdown":
            elapsed   = time.time() - countdown_t
            remaining = COUNTDOWN_SECS - int(elapsed)
            if remaining <= 0:
                state   = "flash"
                flash_t = time.time()
            else:
                cv2.imshow(WIN, compose_countdown(
                    raw, remaining, len(photo_frames) + 1, FILTERS[filter_idx]))
            if key == 27:
                state = "idle"

        # ── FLASH ────────────────────────────────────────────────
        elif state == "flash":
            if time.time() - flash_t < 0.10:
                cv2.imshow(WIN, compose_flash())
            else:
                captured = apply_filter(raw.copy(), FILTERS[filter_idx])
                photo_frames.append(captured)
                ts    = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                ppath = os.path.join(CAPTURE_DIR, f"photo_{ts}_{len(photo_frames)}.jpg")
                cv2.imwrite(ppath, captured, [cv2.IMWRITE_JPEG_QUALITY, 92])
                print(f"  shot {len(photo_frames)} -> {os.path.basename(ppath)}")
                if len(photo_frames) >= 3:
                    state = "developing"
                else:
                    delay_t = time.time()
                    state   = "delay"

        # ── DELAY ────────────────────────────────────────────────
        elif state == "delay":
            if time.time() - delay_t >= INTER_DELAY:
                state       = "countdown"
                countdown_t = time.time()
            else:
                cv2.imshow(WIN, compose_countdown(
                    raw, "...", len(photo_frames) + 1, FILTERS[filter_idx]))

        # ── DEVELOPING ───────────────────────────────────────────
        elif state == "developing":
            cv2.imshow(WIN, compose_developing())
            cv2.waitKey(1)
            strip_img, strip_path = make_strip(
                photo_frames, session_id + 1, FILTERS[filter_idx]
            )
            recent_photos = sorted(
                [os.path.join(CAPTURE_DIR, f)
                 for f in os.listdir(CAPTURE_DIR) if f.endswith(".jpg")]
            )[-3:]
            session_id = db_save(con, strip_path, recent_photos, FILTERS[filter_idx])
            print(f"  strip #{session_id:04d} -> {os.path.basename(strip_path)}")
            state = "review"

        # ── REVIEW ───────────────────────────────────────────────
        elif state == "review":
            cv2.imshow(WIN, compose_review(strip_img, session_id, FILTERS[filter_idx]))
            if key in (ord('d'), ord('D')):
                db_delete(con, session_id)
                print(f"  session #{session_id:04d} deleted.")
                state = "idle"
                photo_frames = []
            elif key in (ord('e'), ord('E')):
                edit_filter = filter_idx
                edit_sid    = session_id
                state       = "edit"
            elif key in (ord('n'), ord('N'), ord(' ')):
                state = "idle"
                photo_frames = []
            elif key in (ord('q'), ord('Q'), 27):
                break

        # ── EDIT ─────────────────────────────────────────────────
        elif state == "edit":
            cv2.imshow(WIN, compose_edit(raw, edit_filter))
            if key in (81, ord('a'), ord('A')):   # left
                edit_filter = (edit_filter - 1) % len(FILTERS)
            elif key in (83, ord('d'), ord('D')):  # right — note: also 'd' for delete, but only in edit
                edit_filter = (edit_filter + 1) % len(FILTERS)
            elif key == 13:   # enter
                new_fn = FILTERS[edit_filter]
                filter_idx = edit_filter
                cv2.imshow(WIN, compose_developing())
                cv2.waitKey(1)
                strip_img, strip_path = make_strip(photo_frames, edit_sid, new_fn)
                db_update_filter(con, edit_sid, new_fn, strip_path)
                session_id = edit_sid
                print(f"  strip #{edit_sid:04d} re-rendered [{new_fn}]")
                state = "review"
            elif key == 27:
                state = "review"

        # ── GALLERY ──────────────────────────────────────────────
        elif state == "gallery":
            sessions = db_list(con, 50)
            cv2.imshow(WIN, compose_gallery(sessions, gallery_idx, gallery_off))
            if key in (82, ord('w'), ord('W')):   # up
                gallery_idx = max(0, gallery_idx - 1)
                gallery_off = max(0, gallery_off - 1)
            elif key in (84, ord('s'), ord('S')): # down
                gallery_idx = min(len(sessions) - 1 if sessions else 0, gallery_idx + 1)
                gallery_off = max(0, gallery_idx - 8)
            elif key in (ord('x'), ord('X')):     # delete
                if sessions and 0 <= gallery_idx < len(sessions):
                    sid_del = sessions[gallery_idx][0]
                    db_delete(con, sid_del)
                    print(f"  session #{sid_del:04d} deleted.")
                    gallery_idx = max(0, gallery_idx - 1)
            elif key in (ord('b'), ord('B'), 27):
                state = "idle"
            elif key in (ord('q'), ord('Q')):
                break

    cap.release()
    cv2.destroyAllWindows()
    con.close()
    print(f"\n  strips  -> {STRIPS_DIR}")
    print(f"  db      -> {DB_PATH}\n")


if __name__ == "__main__":
    run_booth()
