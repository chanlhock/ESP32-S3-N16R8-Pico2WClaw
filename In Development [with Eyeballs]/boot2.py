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
# 30/12/2026     Bernard Chan    Added code for supporting 2 eyeballs using GC9A01
#
# Description: Boot script for Pico2WClaw on the ESP32-S3 M16R8.
#              Runs on power-up / reset. Connects to WiFi and starts
#              the agent serial loop.
#
# boot2.py is licensed under the GNU General Public License v3.0
# Permissions of this strong copyleft license are conditioned on making
# available complete source code of licensed works and modifications,
# which include larger works using a licensed work, under the same
# license. Copyright and license notices must be preserved. Contributors
# provide an express grant of patent rights.
#######################################################################################

import os
import time
import machine
import utime
from machine import Pin

import config
import neopixel

from config import LED_PIN

# Capture the on-device config.py text so /exit can rewrite watchdog flags.

# ------------------------------------------------------------------
# WiFi connection
# ------------------------------------------------------------------
def connect_wifi(ssid, password, timeout=20):
    import network
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    # Disable Wi-Fi power save: PM latency spikes can cause audio dropouts.
    try:
        wlan.config(pm=wlan.PM_NONE)
    except Exception as e:
        print("[wifi] power-save disable failed:", e)
    if wlan.isconnected():
        print("[wifi] already connected:", wlan.ifconfig())
        return wlan

    print(f"[wifi] connecting to {ssid} ...")
    wlan.connect(ssid, password)

    for i in range(timeout):
        if wlan.isconnected():
            print("[wifi] connected:", wlan.ifconfig())
            return wlan
        time.sleep(1)
        print(f"[wifi] waiting... ({i+1}/{timeout})")

    print("[wifi] FAILED to connect")
    return wlan

def _boot_tts(timeout=30):
    """Create the configured TTS backend for boot messages."""
    backend = str(getattr(config, "TTS_BACKEND", "kokoro")).lower()
    if backend == "kokoro":
        from kokoro_tts_local import KokoroTTS
        return KokoroTTS(
            host=getattr(config, "TTS_LOCAL_HOST", "192.168.0.10"),
            port=getattr(config, "TTS_LOCAL_PORT", 8000),
            voice=getattr(config, "TTS_LOCAL_VOICE", "zf_001"),
            lang=getattr(config, "TTS_LOCAL_LANG", "cmn"),
            speed=getattr(config, "TTS_LOCAL_SPEED", 1.0),
            max_chars=getattr(config, "TTS_MAX_CHARS", 2000),
            timeout=timeout,
            short_timeout=timeout,
            ibuf=getattr(config, "TTS_LOCAL_IBUF", 65536),
        )
    if backend == "deepseek":
        from deepseek_tts import DeepSeekTTS
        return DeepSeekTTS(
            voice_id=getattr(config, "TTS_VOICE", None),
            max_chars=getattr(config, "TTS_MAX_CHARS", 2000),
            timeout=timeout,
        )
    raise ValueError("unsupported TTS_BACKEND: " + backend)

def speak_boot(text,delay):
    if config.TTS_ENABLED:
        tts = None
        try:
            tts = _boot_tts(timeout=30)
            ok = tts.speak(text)
            print("[boot] TTS "+text+":", "ok" if ok else "failed")

            if ok:
                # Let the I2S DMA finish before deinit.
                utime.sleep(delay)
        except Exception as e:
            print("[boot] TTS boot message skipped:", e)
        finally:
            if tts is not None:
                tts.close()



# ------------------------------------------------------------------
# Main entry
# ------------------------------------------------------------------
_eyeballs = None


def main():
    # ---- Watchdog ----
    def _wdt_feed_timer(t):
        if config.WDT is not None and config.WATCHDOG_ENABLED:
            try:
                config.WDT.feed()
            except Exception:
                pass

    if config.WATCHDOG_ENABLED:
        config.WDT = machine.WDT(timeout=config.WATCHDOG_TIMEOUT_MS)
        _wdt_timer = machine.Timer(-1)
        config._wdt_timer = _wdt_timer
        _wdt_timer.init(period=config.WATCHDOG_FEED_INTERVAL_MS, mode=machine.Timer.PERIODIC, callback=_wdt_feed_timer)

    # Record reset cause as early as possible
    config._wdt_reset_cause = machine.reset_cause()
    # ---- End watchdog ----
    # ---- Watchdog logging ----

    def _log_wdt_reset():
        """Log a WDT overflow reset to /wdt.log using UTC+8 local time."""
        if config._wdt_reset_cause != machine.WDT_RESET:
            return
        try:
            # Only log if we have a usable NTP time
            if time.time() <= 0:
                return
        except Exception:
            return
        try:
            # MicroPython time.time() is UTC epoch; localtime() gives UTC
            t = time.localtime()
            # Convert to UTC+8
            t8 = (t[0], t[1], t[2],
                  (t[3] + 8) % 24,
                  t[4], t[5], t[6], t[7], t[8])
            stamp = time.strftime("%Y-%m-%d %H:%M:%S+0800", t8)
        except Exception:
            stamp = "unknown-time"
        entry = "WDT_RESET|{0}\n".format(stamp)
        try:
            with open(config.WATCHDOG_LOG_FILE, "r") as f:
                lines = f.readlines()
        except Exception:
            lines = []
        lines.append(entry)
        try:
            max_lines = config.WATCHDOG_LOG_MAX_LINES
        except Exception:
            max_lines = 20
        if max_lines:
            lines = lines[-max_lines:]
        try:
            with open(config.WATCHDOG_LOG_FILE, "w") as f:
                f.write("".join(lines))
        except Exception as e:
            print("[wdt] log write failed:", e)

    config._wdt_reset_cause = machine.reset_cause()
    # ---- End watchdog logging ----

    # Onboard LED (GPIO48 on ESP32-S3 Super Mini)
    # Set onboard LED to GREEN and turn ON
    pin = machine.Pin(LED_PIN, machine.Pin.OUT)
    np = neopixel.NeoPixel(pin, 1)
    np[0] = (0, 50, 0)
    np.write()
    
    # Initialise display + buzzer (non-fatal if missing)
    from display import boot_splash, set_status, clear
    clear()

    print("\n" + "=" * 90)
    print("  Pico2WClaw booting...")
    print("=" * 90)
    
    wlan = connect_wifi(config.WIFI_SSID, config.WIFI_PASSWORD)

    if not wlan.isconnected():
        print("[boot] WiFi failed. Serial mode only (no LLM).")
        set_status("wifi_fail", beep_type="error")
    else:
        set_status("wifi_ok", beep_type="success")
        # Sync time via NTP (best-effort, ignore failure)
        try:
            import ntptime
            ntptime.settime()
            print("[boot] time synced via NTP")
        except Exception as e:
            print("[boot] NTP skipped:", e)
        speak_boot("系统起动啦",1)   # Booting up
    boot_splash()
    
    # Log a WDT reset if this boot was caused by the watchdog
    _log_wdt_reset()

    # Set onboard LED to OFF 
    np[0] = (0, 0, 0)
    np.write()
    
    # Start agent
    from agent import Agent
    agent = Agent()
    set_status("ready", beep_type="click")
    try:
        if getattr(agent, "cron", None) is not None:
            print("[boot] cron jobs loaded:", len(agent.cron.list_jobs()))
    except Exception:
        pass

    # Start Telegram polling in a background thread so its HTTP blocking
    # never delays the main loop (serial REPL + timer callbacks).
    # The default MicroPython thread stack is only 4 KiB, which is too small
    # for the agent/HTTP/JSON call path. Raise it before creating the thread
    # (serial runs on the main thread, which has the larger default stack).
    def _start_tg_timer():
        try:
            tg_timer = machine.Timer(-1)
            agent._tg_timer = tg_timer
            def _tg_tick(_t):
                if getattr(agent, "_telegram_running", True):
                    agent._telegram_due = True
            tg_timer.init(period=3000, mode=machine.Timer.PERIODIC, callback=_tg_tick)
            print("[boot] Telegram timer fallback started")
        except Exception as e2:
            print("[boot] Telegram poller failed:", e2)

    def _start_eyeballs():
        """Start the optional eyeball thread. Never raise: a display failure
        must not take down the agent, serial loop or Telegram polling."""
        global _eyeballs
        if not getattr(config, "EYEBALL_ENABLE", False):
            print("[boot] eyeballs disabled (EYEBALL_ENABLE=False)")
            return None
        try:
            import eyeballs
            _eyeballs = eyeballs.start_eyeballs(
                agent=agent,
                config=config,
            )
            if _eyeballs is not None:
                print("[boot] eyeball thread started")
            else:
                print("[boot] eyeball thread could not start")
        except Exception as e:
            print("[boot] eyeball start failed:", e)
            _eyeballs = None
        return _eyeballs

    def _stop_eyeballs():
        global _eyeballs
        if _eyeballs is None:
            return
        try:
            _eyeballs.stop()
        except Exception as e:
            print("[boot] eyeball stop failed:", e)
        _eyeballs = None

    _start_eyeballs()
    if _eyeballs is not None:
        try:
            import eyeballs
            if not eyeballs.boot_startup_logo(8000):
                print("[boot] startup logo not shown")
        except Exception as e:
            print("[boot] startup logo failed:", e)

    if getattr(config, "TELEGRAM_BOT_TOKEN", ""):
        try:
            import _thread
            # Must be set BEFORE start_new_thread: _thread.stack_size() only
            # applies to newly created threads, so setting it inside the
            # worker (as agent.telegram_loop did) did not resize this one.
            try:
                _thread.stack_size(24 * 1024)
            except Exception as e_stack:
                print("[boot] stack_size failed:", e_stack)
            agent._telegram_alive = True
            def _tg_worker():
                try:
                    while getattr(agent, "_telegram_running", True):
                        try:
                            had_work = agent.telegram_loop()
                            if had_work:
                                print("> ", end="")
                        except Exception as e:
                            print("[telegram] thread error:", e)
                        time.sleep(1)
                finally:
                    agent._telegram_alive = False
            _thread.start_new_thread(_tg_worker, ())
            print("[boot] Telegram thread started (24 KiB stack, set before start)")
        except (ImportError, OSError) as e:
            print("[boot] Telegram thread unavailable:", e)
            _start_tg_timer()
    speak_boot("床前明月光，疑是地上霜。举头望明月，低头思故乡。",3)  
    #speak_boot("Warm summer sun, Shine kindly here, Warm southern wind, Blow softly here. Green sod above,Lie light, lie light. Good night, dear heart, Good night, good night.",3)  # Agent is ready for command
    speak_boot("Pico2WClaw ready.",3)  # Agent is ready for command
    agent.serial_loop()
    agent.stop()
    _stop_eyeballs()
    # Wait briefly for the Telegram worker thread to actually exit.
    for _ in range(80):
        if not getattr(agent, "_telegram_alive", False):
            break
        time.sleep(0.1)
    print("[agent] stopped.")


try:
    main()
except Exception as e:
    print("[boot] fatal error:", e)
    import sys
    sys.print_exception(e)
