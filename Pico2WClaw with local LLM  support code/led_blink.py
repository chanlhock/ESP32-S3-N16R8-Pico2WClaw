#######################################################################################
# Python program for tiny MicroPython based Autonomous AI Agent in ESP32 S3
#
# Copyright (c) 2026 Bernard Chan
# chanlhock@gmail.com
#
# Date           Author          Notes
# 24/11/2026     Bernard Chan    Initial release
# 15/12/2026     Bernard Chan    Ported from RPi Pico 2 W to ESP32 S3 Super Mini
# 23/12/2026     Bernard Chan    Ported from ESP32 S3 Super Mini to ESP32-S3 N16R8
#
# Description: Persistent onboard-LED blink helper for ESP32-S3 Super Mini.
#              GPIO48 drives the red LED (active high).
#              A module-scoped Timer keeps blinking even after exec_code() returns.
#
#              Blink timing is guarded by a minimum-gap check so that occasional
#              delayed timer callbacks cannot produce visible on-off spikes.
#
# led_blink.py is licensed under the GNU General Public License v3.0
# Permissions of this strong copyleft license are conditioned on making
# available complete source code of licensed works and modifications,
# which include larger works using a licensed work, under the same
# license. Copyright and license notices must be preserved. Contributors
# provide an express grant of patent rights.
#######################################################################################

import machine
import time
import neopixel

from config import LED_PIN

ON_COLOR = (0, 50, 0)  # Green at safe brightness (R, G, B)
OFF_COLOR = (0, 0, 0)

class _Blinker:
    def __init__(self):
        self.t = None
        self.running = False
        self.last_toggle_ms = 0
        self.np = None
        #self.led = None
        self.state = False
        self.period_ms = 0
        
    def _write_led(self, is_on):
        if self.np is None:
            return
        self.state = is_on
        self.np[0] = ON_COLOR if is_on else OFF_COLOR
        self.np.write()

    def _do_toggle(self, _):
        if not self.running or self.np is None:
            return
        self._write_led(not self.state)
        
    def _toggle(self, _):
        #if not self.running or self.led is None:
        if not self.running or self.np is None:
            return
        now = time.ticks_ms()
        min_gap = max(1, self.period_ms // 4)
        if time.ticks_diff(now, self.last_toggle_ms) < min_gap:
            return
        self.last_toggle_ms = now
        #self.led.value(1 if self.led.value() == 0 else 0)
        self._write_led(not self.state)
        
    def start(self, period_ms):
        self.stop()
        try:
            pin = machine.Pin(LED_PIN, machine.Pin.OUT)
            self.np = neopixel.NeoPixel(pin, 1)
            self._write_led(False)
            #self.led = machine.Pin(48, machine.Pin.OUT)
        except Exception as e:
            return "Error: onboard LED unavailable (%s)" % e
        
        self.running = True
        self.period_ms = max(1, min(10000, int(period_ms)))
        self.last_toggle_ms = 0
        try:
            self.t = machine.Timer(0)
        except Exception:
            self.t = machine.Timer(-1)
        self.t.init(period=self.period_ms, mode=machine.Timer.PERIODIC, callback=self._toggle)
        return "Blinking with period %s ms (%s s ON, %s s OFF)" % (
            self.period_ms,
            self.period_ms // 1000,
            self.period_ms // 1000,
        )

    def stop(self):
        self.running = False
        self.last_toggle_ms = 0
        if self.t:
            try:
                self.t.deinit()
            except Exception:
                pass
            self.t = None
        #if self.led:
        if self.np:
            try:
                self._write_led(False)
                #self.led.off()
            except Exception:
                pass
            self.np = None
            #self.led = None
        return "Blink stopped"

    def manual_toggle(self):
        if self.np is None:
            pin = machine.Pin(LED_PIN, machine.Pin.OUT)
            self.np = neopixel.NeoPixel(pin, 1)
        self._write_led(not self.state)
        
_blinker = _Blinker()


def start(freq_hz=1):
    """Start blinking the onboard LED at `freq_hz` (Hz). Use this for persistent blinking."""
    hz = float(freq_hz)
    if hz <= 0:
        hz = 1.0
    if hz > 50:
        hz = 50.0
    period_ms = int(1000 / hz)
    return _blinker.start(period_ms)


def start_period(period_ms=1000):
    """Start blinking the onboard LED with explicit period in ms.
    The LED stays in each state for `period_ms` milliseconds.
    Example: period_ms=2000 means 2s ON, 2s OFF.
    """
    return _blinker.start(period_ms)


def stop():
    """Stop blinking and turn the LED off."""
    return _blinker.stop()


def toggle():
    """Single manual toggle."""
    _blinker.manual_toggle()
    return "toggled"
