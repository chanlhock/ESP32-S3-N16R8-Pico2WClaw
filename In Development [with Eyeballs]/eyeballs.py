#######################################################################################
# Python program for tiny MicroPython based Autonomous AI Agent in ESP32 S3 
#
# Copyright (c) 2026 Bernard Chan
# chanlhock@gmail.com
#
# Date           Author          Notes
# 24/11/2026     Bernard Chan    Initial release
# 15/12/2026     Bernard Chan    Ported from RPi Pico 2 W to ESP32 S3 Super Mini
# 23/12/2026     Bernard Chan    Ported from ESP32 S3 Super Mini to ESP32-S3 N16R8blic
# 30/12/2026     Bernard Chan    Added code for supporting 2 eyeballs using GC9A01
#
# Description: Dual GC9A01 eyeball display for Pico2WClaw
#              The eyeball thread owns the SPI bus and both GC9A01 panels.
#              It polls the agent's emotion_status every tiny MicroPython based
#              Autonomous AI Agent in ESP32 S3EYEBALL_INTERVAL_S seconds.
#              When the status changes it eases the current pose to the new
#              expression over a short transition, then loops that expression's
#              idle animation (breathing, slow look shifts and periodic blinks)
#              until the status changes again.
#              There is no shared lock with the serial/Telegram loops and no
#              network or TTS work in this thread.
#
# eyeballs.py is licensed under the GNU General Public License v3.0
# Permissions of this strong copyleft license are conditioned on making
# available complete source code of licensed works and modifications,
# which include larger works using a licensed work, under the same
# license. Copyright and license notices must be preserved. Contributors
# provide an express grant of patent rights.
#######################################################################################
import gc
import math
import time

try:
    import _thread
except ImportError:  # pragma: no cover - host syntax check
    _thread = None


W = 240
H = 240
EYE_R = 112
LID_RX = 125
LID_RY = 98

SPI_BUS_ID = 1
SPI_BAUDRATE = 40_000_000
PIN_SCL = 12
PIN_SDA = 11
PIN_DC = 17
PIN_LEFT_CS = 18
PIN_LEFT_RST = 14
PIN_RIGHT_CS = 13
PIN_RIGHT_RST = 21
LEFT_ROTATION = 1
RIGHT_ROTATION = 3


def c565(r, g, b):
    c = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
    return ((c & 0xFF) << 8) | (c >> 8)


BG_BLACK = c565(0, 0, 0)
PUPIL_BLACK = c565(5, 8, 12)
CATCHLIGHT = c565(255, 255, 255)

NORMAL_THEME = {
    "sclera": (c565(165, 180, 198), c565(220, 228, 240), c565(250, 252, 255)),
    "iris": (c565(10, 45, 85), c565(25, 115, 190), c565(75, 175, 240), c565(145, 220, 255)),
    "lids": (c565(135, 206, 250), c565(195, 235, 255), c565(105, 180, 235), c565(65, 135, 200), c565(25, 65, 115)),
}

ANGRY_THEME = {
    "sclera": (c565(165, 35, 10), c565(225, 85, 15), c565(255, 165, 45)),
    "iris": (c565(80, 5, 0), c565(200, 20, 5), c565(255, 120, 0), c565(255, 225, 80)),
    "lids": (c565(215, 55, 20), c565(255, 135, 45), c565(175, 35, 10), c565(125, 15, 5), c565(60, 5, 0)),
}

IRIS_RAYS = [(math.cos(i * math.pi / 18), math.sin(i * math.pi / 18)) for i in range(36)]

EXPRESSIONS = {
    "neutral":   {"top": 0.68, "bot": 0.70, "slant":  0.00, "pupil": 21, "theme": NORMAL_THEME},
    "surprised": {"top": 0.95, "bot": 0.95, "slant":  0.00, "pupil": 16, "theme": NORMAL_THEME},
    "happy":     {"top": 0.72, "bot": 0.36, "slant":  0.00, "pupil": 23, "theme": NORMAL_THEME},
    "angry":     {"top": 0.52, "bot": 0.58, "slant":  0.85, "pupil": 17, "theme": ANGRY_THEME},
    "sad":       {"top": 0.58, "bot": 0.74, "slant": -0.75, "pupil": 24, "theme": NORMAL_THEME},
    "sleepy":    {"top": 0.30, "bot": 0.68, "slant":  0.00, "pupil": 20, "theme": NORMAL_THEME},
}

# Idle-cycle lengths and blink intervals per expression.  The active loop wraps
# these modulo values, so the animation repeats indefinitely until status changes.
EMOTION_CYCLE_S = {
    "neutral":   5.0,
    "surprised": 3.0,
    "happy":     4.0,
    "angry":     5.0,
    "sad":       6.0,
    "sleepy":    8.0,
}
EMOTION_BLINK_S = {
    "neutral":   5.0,
    "surprised": 2.5,
    "happy":     3.5,
    "angry":     7.0,
    "sad":       4.5,
    "sleepy":    7.0,
}
TRANSITION_MS = 800
BLINK_MS = 240

# Startup logo: boot_logo.bin is a 240x240 RGB565 image generated from
# boot_logo_preview.jpg (the full logo, including its caption text), scaled to
# fit entirely inside the r=112 eye circle.  It is shown for
# STARTUP_LOGO_MS milliseconds by the eyeball thread, then the normal
# expression takes over again.
STARTUP_LOGO_MS = 4000
STARTUP_LOGO_FILE = "boot_logo.bin"

# Single running Eyeballs instance, so boot_startup_logo() can be called from
# boot2.py after start_eyeballs() has created the thread.
_ACTIVE_EYEBALLS = None
_STARTUP_LOGO_BUF = None


def ease_in_out(t):
    return t * t * (3.0 - 2.0 * t)


class Eyeballs:
    def __init__(self, get_emotion=None, interval_s=0.25, fps=8,
                 stack_bytes=24 * 1024):
        self._get_emotion = get_emotion or (lambda: "neutral")
        self._interval_s = max(0.1, float(interval_s))
        self._fps = max(1, int(fps))
        self._stack_bytes = int(stack_bytes)

        self._running = False
        self._alive = False
        self._enabled = False
        self._thread = None
        self._unknown_warned = False

        self._emotion = "neutral"
        self._theme = NORMAL_THEME
        self._pose = {
            "look_x": 0.0,
            "look_y": 0.0,
            "top": 0.68,
            "bot": 0.70,
            "slant": 0.0,
            "pupil": 21.0,
        }
        self._transition_from = dict(self._pose)
        self._target_pose = dict(self._pose)
        self._transition_start_ms = 0
        self._transition_dur_ms = TRANSITION_MS
        self._transitioning = False
        self._cycle_start_ms = time.ticks_ms()
        self._next_blink_ms = time.ticks_add(self._cycle_start_ms, 5000)
        self._blink_start_ms = None
        self._blink_end_ms = None
        self._blink_dur_ms = BLINK_MS
        self._last_poll_ms = 0
        self._next_frame_ms = 0
        self._logo_active = False
        self._logo_until_ms = 0

        self._spi = None
        self._dc = None
        self._left = None
        self._right = None
        self._buf = None
        self._fb = None

    # ------------------------------------------------------------------
    # Hardware lifecycle
    # ------------------------------------------------------------------
    def _init_hardware(self):
        import gc9a01py as gc9a01
        from machine import Pin, SPI
        import framebuf

        spi = SPI(SPI_BUS_ID, baudrate=SPI_BAUDRATE,
                  sck=Pin(PIN_SCL), mosi=Pin(PIN_SDA))
        dc = Pin(PIN_DC, Pin.OUT)
        left = gc9a01.GC9A01(
            spi, dc=dc, cs=Pin(PIN_LEFT_CS, Pin.OUT),
            reset=Pin(PIN_LEFT_RST, Pin.OUT), rotation=LEFT_ROTATION,
        )
        right = gc9a01.GC9A01(
            spi, dc=dc, cs=Pin(PIN_RIGHT_CS, Pin.OUT),
            reset=Pin(PIN_RIGHT_RST, Pin.OUT), rotation=RIGHT_ROTATION,
        )

        gc.collect()
        buf = bytearray(W * H * 2)
        fb = framebuf.FrameBuffer(buf, W, H, framebuf.RGB565)

        self._spi = spi
        self._dc = dc
        self._left = left
        self._right = right
        self._buf = buf
        self._fb = fb

    def _shutdown_hardware(self):
        self._left = None
        self._right = None
        self._fb = None
        self._buf = None
        self._spi = None
        self._dc = None
        gc.collect()

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _draw_semicircular_eyelids(self, top_open, bot_open, slant, lid_colors):
        fb = self._fb
        lid_base, lid_hi, lid_tex, lid_crease, lid_lash = lid_colors

        top_edge_y = 120 - int(96 * top_open)
        top_cy = top_edge_y - LID_RY
        fb.ellipse(120, top_cy, LID_RX, LID_RY + 4, lid_lash, True)
        fb.ellipse(120, top_cy, LID_RX, LID_RY, lid_base, True)
        if top_cy > 0:
            fb.fill_rect(0, 0, W, top_cy, lid_base)

        fb.ellipse(120, top_cy - 18, LID_RX - 10, LID_RY, lid_tex, False)
        fb.ellipse(120, top_cy - 19, LID_RX - 10, LID_RY, lid_tex, False)
        fb.ellipse(120, top_cy - 34, LID_RX - 18, LID_RY, lid_hi, False)
        fb.ellipse(120, top_cy - 35, LID_RX - 18, LID_RY, lid_hi, False)
        fb.ellipse(120, top_cy - 12, LID_RX - 6, LID_RY, lid_crease, False)

        if abs(slant) > 0.02:
            brow_y_l = max(0, top_edge_y - int(slant * 28))
            brow_y_r = max(0, top_edge_y + int(slant * 28))
            fb.poly(0, 0, bytearray([0, 0, W, 0, W, brow_y_r, 0, brow_y_l]),
                    lid_base, True)
            fb.line(0, brow_y_l, W, brow_y_r, lid_lash)
            fb.line(0, brow_y_l - 1, W, brow_y_r - 1, lid_lash)
            fb.line(0, brow_y_l - 8, W, brow_y_r - 8, lid_crease)

        bot_edge_y = 120 + int(96 * bot_open)
        bot_cy = bot_edge_y + LID_RY
        fb.ellipse(120, bot_cy, LID_RX, LID_RY + 4, lid_lash, True)
        fb.ellipse(120, bot_cy, LID_RX, LID_RY, lid_base, True)
        if bot_cy < H:
            fb.fill_rect(0, bot_cy, W, H - bot_cy, lid_base)

        fb.ellipse(120, bot_cy + 16, LID_RX - 10, LID_RY, lid_tex, False)
        fb.ellipse(120, bot_cy + 30, LID_RX - 18, LID_RY, lid_hi, False)
        fb.ellipse(120, bot_cy + 11, LID_RX - 6, LID_RY, lid_crease, False)

        for r in range(EYE_R, 146, 2):
            fb.ellipse(120, 120, r, r, BG_BLACK, False)
            fb.ellipse(120, 120, r + 1, r + 1, BG_BLACK, False)
        fb.ellipse(120, 120, EYE_R - 1, EYE_R - 1, lid_crease, False)

    def _draw_eye(self, display, look_x, look_y, top_open, bot_open,
                  slant, pupil_r, theme):
        fb = self._fb
        fb.fill(BG_BLACK)
        s_edge, s_mid, s_center = theme["sclera"]
        c_limbus, c_outer, c_inner, c_fiber = theme["iris"]

        fb.ellipse(120, 120, 110, 110, s_edge, True)
        fb.ellipse(120, 120, 96, 96, s_mid, True)
        fb.ellipse(120, 120, 82, 82, s_center, True)

        if top_open > 0.02 or bot_open > 0.02:
            ix = 120 + int(look_x)
            iy = 120 + int(look_y)
            iris_r = 46
            fb.ellipse(ix, iy, iris_r, iris_r, c_limbus, True)
            fb.ellipse(ix, iy, iris_r - 3, iris_r - 3, c_outer, True)
            fb.ellipse(ix, iy, int(iris_r * 0.68), int(iris_r * 0.68), c_inner, True)

            pr = int(pupil_r)
            for idx, (ca, sa) in enumerate(IRIS_RAYS):
                r_start = pr + 2
                r_end = iris_r - (5 if idx % 2 == 0 else 9)
                fb.line(ix + int(ca * r_start), iy + int(sa * r_start),
                        ix + int(ca * r_end), iy + int(sa * r_end),
                        c_fiber if idx % 2 == 0 else c_outer)

            fb.ellipse(ix, iy, pr, pr, PUPIL_BLACK, True)
            fb.ellipse(ix - 12, iy - 13, 8, 8, CATCHLIGHT, True)
            fb.ellipse(ix - 4, iy - 19, 3, 3, CATCHLIGHT, True)

        self._draw_semicircular_eyelids(top_open, bot_open, slant, theme["lids"])
        display.blit_buffer(self._buf, 0, 0, W, H)

    def _render_both(self):
        if self._left is None or self._right is None:
            return
        p = self._pose
        self._draw_eye(self._left, p["look_x"], p["look_y"], p["top"],
                       p["bot"], p["slant"], p["pupil"], self._theme)
        self._draw_eye(self._right, p["look_x"], p["look_y"], p["top"],
                       p["bot"], -p["slant"], p["pupil"], self._theme)

    def _render_logo(self):
        """Blit the pre-cropped startup logo to both panels."""
        data = _get_startup_logo_buffer()
        if data is None:
            self._render_both()
            return
        if self._left is None or self._right is None:
            return
        self._left.blit_buffer(data, 0, 0, W, H)
        self._right.blit_buffer(data, 0, 0, W, H)

    def _render_logo_if_active(self):
        """Render a logo frame if one is active.  True means a logo frame was
        drawn and the caller should skip the normal emotion update for this
        tick."""
        if not self._logo_active:
            return False
        now = time.ticks_ms()
        if time.ticks_diff(now, self._logo_until_ms) < 0:
            self._render_logo()
            return True
        # Logo expired: drop back to the normal expression.
        self._logo_active = False
        self._render_both()
        return False

    def show_startup_logo(self, duration_ms=STARTUP_LOGO_MS):
        """Ask the running eyeball thread to show the boot logo for a while.

        Called from the main/Telegram thread; the SPI/display work stays in the
        eyeball thread, so there is no bus contention.
        """
        if not self._enabled:
            print("[eyeball] show_startup_logo(): eyeballs not enabled")
            return False
        self._logo_active = True
        self._logo_until_ms = time.ticks_add(time.ticks_ms(), int(duration_ms))
        return True

    # ------------------------------------------------------------------
    # Pose / emotion state (only touched by the eyeball thread)
    # ------------------------------------------------------------------
    def _base_pose(self, name):
        cfg = EXPRESSIONS[name]
        return {
            "look_x": 0.0,
            "look_y": 0.0,
            "top": float(cfg["top"]),
            "bot": float(cfg["bot"]),
            "slant": float(cfg["slant"]),
            "pupil": float(cfg["pupil"]),
        }

    def _begin_emotion(self, name):
        """Start (or restart) a transition to name.

        Called only when the polled status differs from the current target, so
        a status flip during a transition restarts the blend from the pose that
        is currently on screen.
        """
        if name not in EXPRESSIONS:
            return
        now = time.ticks_ms()
        if name == self._emotion:
            if not self._transitioning:
                # Redundant poll; keep the current cycle running.
                self._cycle_start_ms = now
            return
        self._emotion = name
        self._theme = EXPRESSIONS[name]["theme"]
        self._transition_from = dict(self._pose)
        self._target_pose = self._base_pose(name)
        self._transition_start_ms = now
        self._transition_dur_ms = TRANSITION_MS
        self._transitioning = True
        self._blink_start_ms = None
        self._blink_end_ms = None
        self._next_blink_ms = time.ticks_add(
            now, int(1000 * EMOTION_BLINK_S.get(name, 5.0)))

    def _blend_pose(self, a, b, k):
        return {
            "look_x": a["look_x"] + (b["look_x"] - a["look_x"]) * k,
            "look_y": a["look_y"] + (b["look_y"] - a["look_y"]) * k,
            "top": a["top"] + (b["top"] - a["top"]) * k,
            "bot": a["bot"] + (b["bot"] - a["bot"]) * k,
            "slant": a["slant"] + (b["slant"] - a["slant"]) * k,
            "pupil": a["pupil"] + (b["pupil"] - a["pupil"]) * k,
        }

    def _active_pose(self, emotion, phase):
        """Base expression plus a looping idle offset for one cycle."""
        cfg = EXPRESSIONS[emotion]
        p = {
            "look_x": 0.0,
            "look_y": 0.0,
            "top": float(cfg["top"]),
            "bot": float(cfg["bot"]),
            "slant": float(cfg["slant"]),
            "pupil": float(cfg["pupil"]),
        }
        if emotion == "neutral":
            p["look_x"] = 12.0 * math.sin(2.0 * math.pi * phase)
            p["look_y"] = 3.0 * math.sin(4.0 * math.pi * phase + 0.7)
            p["top"] += 0.02 * math.sin(2.0 * math.pi * phase)
            p["bot"] += 0.02 * math.sin(2.0 * math.pi * phase + 0.4)
        elif emotion == "happy":
            p["look_x"] = 8.0 * math.sin(2.0 * math.pi * phase)
            p["look_y"] = -3.0 + 3.0 * math.sin(4.0 * math.pi * phase)
            p["top"] += 0.01 * math.sin(2.0 * math.pi * phase + 0.3)
            p["bot"] += 0.01 * math.sin(2.0 * math.pi * phase + 0.8)
        elif emotion == "surprised":
            p["look_x"] = 4.0 * math.sin(4.0 * math.pi * phase)
            p["look_y"] = 2.0 * math.sin(4.0 * math.pi * phase + 0.3)
            p["top"] += 0.015 * math.sin(2.0 * math.pi * phase)
            p["bot"] += 0.015 * math.sin(2.0 * math.pi * phase + 0.6)
        elif emotion == "angry":
            # Keep the glare; add only a slow pressure pulse.
            p["top"] += 0.015 * math.sin(2.0 * math.pi * phase)
            p["bot"] += 0.015 * math.sin(2.0 * math.pi * phase + 0.5)
        elif emotion == "sad":
            p["look_y"] = -6.0 * math.sin(2.0 * math.pi * phase)
            p["top"] += 0.02 * math.sin(2.0 * math.pi * phase + 0.5)
            p["bot"] += 0.02 * math.sin(2.0 * math.pi * phase + 1.0)
        elif emotion == "sleepy":
            p["look_x"] = 3.0 * math.sin(2.0 * math.pi * phase)
            p["look_y"] = 5.0 * math.sin(2.0 * math.pi * phase + 0.5)
            p["top"] += 0.025 * math.sin(4.0 * math.pi * phase)
            p["bot"] += 0.015 * math.sin(4.0 * math.pi * phase + 0.4)
        return p

    def _start_blink(self, now):
        self._blink_start_ms = now
        self._blink_end_ms = time.ticks_add(now, self._blink_dur_ms)
        self._next_blink_ms = time.ticks_add(
            self._blink_end_ms,
            int(1000 * EMOTION_BLINK_S.get(self._emotion, 5.0)))

    def _blink_amount(self, now):
        if self._blink_end_ms is None or now >= self._blink_end_ms:
            return 0.0
        k = time.ticks_diff(now, self._blink_start_ms) / float(self._blink_dur_ms)
        if k < 0.0:
            k = 0.0
        elif k > 1.0:
            k = 1.0
        split = 0.45
        if k < split:
            return ease_in_out(k / split)
        return 1.0 - ease_in_out((k - split) / (1.0 - split))

    def _update_pose(self, now):
        """Compute the pose for the current frame; does not render."""
        if self._transitioning:
            p = self._transition_from
            t = self._target_pose
            k = time.ticks_diff(now, self._transition_start_ms) / float(self._transition_dur_ms)
            if k >= 1.0:
                k = 1.0
                self._transitioning = False
                self._cycle_start_ms = now
                self._next_blink_ms = time.ticks_add(
                    now, int(1000 * EMOTION_BLINK_S.get(self._emotion, 5.0)))
            else:
                k = ease_in_out(k)
            self._pose = self._blend_pose(p, t, k)
            return

        cycle_s = float(EMOTION_CYCLE_S.get(self._emotion, 4.0))
        phase = time.ticks_diff(now, self._cycle_start_ms) / (cycle_s * 1000.0)
        self._pose = self._active_pose(self._emotion, phase % 1.0)

        if self._blink_end_ms is not None and now >= self._blink_end_ms:
            self._blink_end_ms = None
            self._blink_start_ms = None
        if self._blink_end_ms is None and now >= self._next_blink_ms:
            self._start_blink(now)

        b = self._blink_amount(now)
        if b > 0.0:
            self._pose["top"] *= (1.0 - b)
            self._pose["bot"] *= (1.0 - b)

    def _read_emotion(self):
        try:
            value = self._get_emotion()
        except Exception as e:
            print("[eyeball] emotion getter failed:", e)
            return self._emotion
        if value is None:
            return self._emotion
        name = str(value).strip().lower()
        if name not in EXPRESSIONS:
            if name and name != self._emotion and not self._unknown_warned:
                print("[eyeball] ignoring unknown emotion:", name)
                self._unknown_warned = True
            return self._emotion
        self._unknown_warned = False
        return name

    # ------------------------------------------------------------------
    # Thread
    # ------------------------------------------------------------------
    def _run(self):
        self._alive = True
        try:
            if not self._render_logo_if_active():
                self._render_both()
            self._last_poll_ms = time.ticks_ms()
            self._next_frame_ms = self._last_poll_ms
            frame_ms = max(20, int(1000 / self._fps))
            poll_ms = max(100, int(self._interval_s * 1000))

            while self._running:
                now = time.ticks_ms()
                if self._render_logo_if_active():
                    # Hold the logo at the frame cadence and skip emotion polls
                    # until it expires.
                    self._next_frame_ms = time.ticks_add(self._next_frame_ms, frame_ms)
                    if time.ticks_diff(now, self._next_frame_ms) > 0:
                        self._next_frame_ms = time.ticks_add(now, frame_ms)
                    time.sleep_ms(20)
                    continue

                if time.ticks_diff(now, self._last_poll_ms) >= poll_ms:
                    emo = self._read_emotion()
                    if emo != self._emotion:
                        self._begin_emotion(emo)
                    self._last_poll_ms = now

                if time.ticks_diff(now, self._next_frame_ms) >= 0:
                    self._update_pose(now)
                    self._render_both()
                    self._next_frame_ms = time.ticks_add(self._next_frame_ms, frame_ms)
                    if time.ticks_diff(now, self._next_frame_ms) > 0:
                        self._next_frame_ms = time.ticks_add(now, frame_ms)

                next_frame = self._next_frame_ms
                next_poll = time.ticks_add(self._last_poll_ms, poll_ms)
                delay = time.ticks_diff(next_frame, now)
                pd = time.ticks_diff(next_poll, now)
                if pd < delay:
                    delay = pd
                if delay < 0:
                    delay = 0
                if delay > 100:
                    delay = 100
                time.sleep_ms(delay)
        except Exception as e:
            print("[eyeball] thread error:", e)
        finally:
            self._alive = False
            self._running = False

    def start(self):
        if self._enabled:
            return self._alive
        if _thread is None:
            print("[eyeball] _thread unavailable")
            return False
        try:
            self._init_hardware()
        except Exception as e:
            print("[eyeball] init failed:", e)
            self._shutdown_hardware()
            return False

        self._enabled = True
        self._running = True
        self._alive = False
        self._emotion = "neutral"
        self._theme = NORMAL_THEME
        self._pose = {
            "look_x": 0.0,
            "look_y": 0.0,
            "top": 0.68,
            "bot": 0.70,
            "slant": 0.0,
            "pupil": 21.0,
        }
        self._transition_from = dict(self._pose)
        self._target_pose = dict(self._pose)
        self._transition_start_ms = 0
        self._transition_dur_ms = TRANSITION_MS
        self._transitioning = False
        self._cycle_start_ms = time.ticks_ms()
        self._next_blink_ms = time.ticks_add(self._cycle_start_ms, 5000)
        self._blink_start_ms = None
        self._blink_end_ms = None
        self._last_poll_ms = time.ticks_ms()
        self._next_frame_ms = self._last_poll_ms

        try:
            _thread.stack_size(self._stack_bytes)
        except Exception as e:
            print("[eyeball] stack_size failed:", e)
        try:
            self._thread = _thread.start_new_thread(self._run, ())
        except Exception as e:
            print("[eyeball] thread start failed:", e)
            self._enabled = False
            self._shutdown_hardware()
            return False
        return True

    def stop(self, timeout_s=2.0):
        global _ACTIVE_EYEBALLS
        if not self._enabled and not self._alive:
            return True
        self._running = False
        deadline = time.ticks_add(time.ticks_ms(), int(timeout_s * 1000))
        while self._alive and time.ticks_diff(time.ticks_ms(), deadline) < 0:
            time.sleep_ms(50)
        if self._alive:
            print("[eyeball] stop timeout; thread still active")
            return False
        print("[eyeball] stopped")
        self._enabled = False
        self._shutdown_hardware()
        if _ACTIVE_EYEBALLS is self:
            _ACTIVE_EYEBALLS = None
        return True


def _get_startup_logo_buffer():
    """Load boot_logo.bin once and return a 240x240 RGB565 buffer."""
    global _STARTUP_LOGO_BUF
    if _STARTUP_LOGO_BUF is not None:
        return _STARTUP_LOGO_BUF
    try:
        f = open(STARTUP_LOGO_FILE, "rb")
        try:
            data = f.read()
        finally:
            f.close()
    except Exception as e:
        print("[eyeball] cannot load", STARTUP_LOGO_FILE, ":", e)
        return None
    if len(data) != W * H * 2:
        print("[eyeball]", STARTUP_LOGO_FILE, "is", len(data),
              "bytes; expected", W * H * 2)
        return None
    _STARTUP_LOGO_BUF = data
    return _STARTUP_LOGO_BUF


def boot_startup_logo(duration_ms=STARTUP_LOGO_MS):
    """Show the startup logo on both eyes, then return to normal emotion.

    Call this after start_eyeballs() has created the eyeball thread, for example
    in boot2.py immediately after the agent/eyeballs are started.  The actual
    SPI writes stay in the eyeball thread; this function only sets the logo
    deadline.
    """
    eb = _ACTIVE_EYEBALLS
    if eb is None:
        print("[eyeball] boot_startup_logo(): eyeballs not started; "
              "call start_eyeballs() first")
        return False
    if _get_startup_logo_buffer() is None:
        return False
    return eb.show_startup_logo(duration_ms)


def start_eyeballs(agent=None, config=None, get_emotion=None):
    """Start the eyeball thread if EYEBALL_ENABLE is true.

    Returns the Eyeballs instance on success, or None if disabled/failed.
    """
    global _ACTIVE_EYEBALLS
    if _ACTIVE_EYEBALLS is not None and _ACTIVE_EYEBALLS._enabled:
        print("[eyeball] start_eyeballs(): already running; reusing instance")
        return _ACTIVE_EYEBALLS
    if config is None:
        import config as _config
        config = _config
    if not getattr(config, "EYEBALL_ENABLE", False):
        return None

    if get_emotion is None:
        if agent is None:
            def get_emotion():
                return "neutral"
        else:
            def get_emotion():
                return getattr(agent, "emotion_status", "neutral")

    eyeballs = Eyeballs(
        get_emotion=get_emotion,
        interval_s=getattr(config, "EYEBALL_INTERVAL_S", 2),
        fps=getattr(config, "EYEBALL_FPS", 4),
        stack_bytes=getattr(config, "EYEBALL_STACK_BYTES", 24 * 1024),
    )
    _ACTIVE_EYEBALLS = eyeballs
    if eyeballs.start():
        return eyeballs
    _ACTIVE_EYEBALLS = None
    return None