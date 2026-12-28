#######################################################################################
# Python program for tiny MicroPython based Autonomous AI Agent in ESP32 S3 
#
# Copyright (c) 2026 Bernard Chan
# chanlhock@gmail.com
#
# Date           Author          Notes
# 24/11/2026     Bernard Chan    Initial release
# 15/12/2026     Bernard Chan    Ported from RPi Pico 2 W to ESP32 S3 Super Mini
# 17/12/2026     Bernard Chan    Implemented Deekseek TTS for agent's LLM response
# 22/12/2026     Bernard Chan    Implemented local server Kokoro TTS for agent's
#                                LLM response
# 23/12/2026     Bernard Chan    Ported from ESP32 S3 Super Mini to ESP32-S3 N16R8
#
# Description: Local Kokoro TTS backend for Pico2WClaw (ESP32-S3).
#
#              Strict local-only backend. When the Kokoro backend is selected,
#              this class POSTs text to the Kokoro local server and streams the raw
#              24 kHz / 16-bit / mono PCM to the MAX98357A on GPIO 5/6/7.
#
#              This module does NOT fall back to DeepSeek. If the local server or
#              I2S playback fails, speak() returns False and the caller should leave
#              TTS off / text-only.
#
# kokoro_tts_local.py is licensed under the GNU General Public License v3.0
# Permissions of this strong copyleft license are conditioned on making
# available complete source code of licensed works and modifications,
# which include larger works using a licensed work, under the same
# license. Copyright and license notices must be preserved. Contributors
# provide an express grant of patent rights.
##############################################################################################################################################################################

import network
import socket
import time
import ujson
import config

try:
    from machine import I2S, Pin
except ImportError:
    I2S = None
    Pin = None

try:
    # Reuse the existing sanitizer so local and cloud TTS get the same text handling.
    from deepseek_tts import sanitize_text as _sanitize_text
except Exception:
    _sanitize_text = None


SAMPLE_RATE = 24000
CHUNK_SIZE = 1024
TRAILING_SILENCE = 2048
DEFAULT_HOST = "192.168.0.10"
DEFAULT_PORT = 8000
DEFAULT_VOICE = "zf_xiaobei"
DEFAULT_LANG = "cmn"
DEFAULT_SPEED = 1.0
DEFAULT_MAX_CHARS = 2000
DEFAULT_TIMEOUT = 30.0
LONG_TEXT_TIMEOUT = 120.0
DEFAULT_IBUF = 65536


def _minimal_sanitize(text, max_chars):
    """Compact fallback when deepseek_tts.sanitize_text is unavailable."""
    if text is None:
        return ""
    text = str(text)

    # Drop URLs first, then markdown links/images, keeping visible text.
    out = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "!" and i + 1 < n and text[i + 1] == "[":
            j = text.find("]", i + 2)
            if j != -1 and j + 1 < n and text[j + 1] == "(":
                k = text.find(")", j + 2)
                if k != -1:
                    alt = text[i + 2:j].strip()
                    if alt:
                        out.append(alt)
                    i = k + 1
                    continue
        if text[i] == "[":
            j = text.find("]", i + 1)
            if j != -1 and j + 1 < n and text[j + 1] == "(":
                k = text.find(")", j + 2)
                if k != -1:
                    label = text[i + 1:j].strip()
                    if label:
                        out.append(label)
                    i = k + 1
                    continue
        low = text[i:i + 8].lower()
        if low.startswith("http://") or low.startswith("https://"):
            j = i
            while j < n and not text[j].isspace():
                j += 1
            i = j
            continue
        if text[i:i + 4].lower() == "www.":
            j = i
            while j < n and not text[j].isspace():
                j += 1
            i = j
            continue
        out.append(text[i])
        i += 1
    text = "".join(out)

    # Remove code ticks and common markdown emphasis markers.
    text = text.replace("`", "")
    text = text.replace("**", "").replace("__", "").replace("~~", "")
    text = text.replace("*", "").replace("~", " ").replace("_", " ")
    text = text.replace("#", " ").replace(">", " ").replace("\\", " ")
    text = text.replace("<", " ").replace(">", " ")
    text = text.replace("&", " and ").replace("%", " percent ").replace("$", " dollars ")
    text = text.replace("+", " plus ").replace("=", " equals ")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u2013", " ").replace("\u2014", " ")
    text = text.replace("\u2026", "...")

    # Collapse whitespace and truncate at a sentence boundary when possible.
    out = []
    prev_space = False
    for ch in text:
        if ch in "\r\n\t":
            ch = " "
        if ch == " ":
            if prev_space:
                continue
            prev_space = True
        else:
            prev_space = False
        out.append(ch)
    text = "".join(out).strip()
    if max_chars <= 0:
        return ""
    if len(text) > max_chars:
        cut = text[:max_chars]
        for i in range(len(cut) - 1, max(0, max_chars - 120), -1):
            if cut[i] in ".!?。！？":
                return cut[:i + 1].strip()
        return cut.rsplit(" ", 1)[0].strip()
    return text


def _create_i2s(sck_pin=config.I2S_BCLK, ws_pin=config.I2S_LRC, sd_pin=config.I2S_DIN, sample_rate=SAMPLE_RATE,
                ibuf=DEFAULT_IBUF):
    if I2S is None or Pin is None:
        raise RuntimeError("I2S hardware is not available")
    return I2S(
        0,
        sck=Pin(sck_pin),
        ws=Pin(ws_pin),
        sd=Pin(sd_pin),
        mode=I2S.TX,
        bits=16,
        format=I2S.MONO,
        rate=sample_rate,
        ibuf=ibuf,
    )


def connect_wifi(ssid, password, timeout_s=15):
    """Connect STA to Wi-Fi and return the network.WLAN object."""
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    # Disable Wi-Fi power save. Power-save latency spikes can starve the
    # 64 KB I2S DMA buffer and make the voice cut out intermittently.
    try:
        wlan.config(pm=wlan.PM_NONE)
    except Exception as e:
        print("Wi-Fi power-save disable failed:", e)
    if not wlan.isconnected():
        print("Connecting to Wi-Fi...")
        wlan.connect(ssid, password)
        start = time.time()
        while not wlan.isconnected():
            if time.time() - start > timeout_s:
                raise RuntimeError("Wi-Fi connection timed out")
            time.sleep(0.5)
    print("Wi-Fi connected! IP:", wlan.ifconfig()[0])
    return wlan


class KokoroTTS:
    """Speak text with the local Kokoro server, streaming PCM to I2S."""

    def __init__(self, host=None, port=None, voice=None, lang=None, speed=None,
                 max_chars=None, timeout=None, short_timeout=None, i2s=None,
                 sck_pin=5, ws_pin=6, sd_pin=7,
                 sample_rate=SAMPLE_RATE, ibuf=DEFAULT_IBUF):
        self.host = host or DEFAULT_HOST
        self.port = int(port or DEFAULT_PORT)
        self.voice = voice or DEFAULT_VOICE
        self.lang = lang or DEFAULT_LANG
        self.speed = DEFAULT_SPEED if speed is None else float(speed)
        self.max_chars = DEFAULT_MAX_CHARS if max_chars is None else int(max_chars)
        self.timeout = DEFAULT_TIMEOUT if timeout is None else float(timeout)
        self.short_timeout = self.timeout if short_timeout is None else float(short_timeout)
        self.sample_rate = int(sample_rate)
        self.ibuf = int(ibuf)

        self.sock = None
        self.addr = None
        self._owns_i2s = i2s is None
        if i2s is not None:
            self.i2s = i2s
        else:
            self.i2s = _create_i2s(sck_pin, ws_pin, sd_pin, sample_rate, ibuf)

        self._carry = bytearray()
        self._buf = bytearray()
        self._rx_buf = bytearray(CHUNK_SIZE)
        self._rx_mv = memoryview(self._rx_buf)
        self._eof = False
        self._audio_started = False

    def _sanitize(self, text):
        if _sanitize_text is not None:
            return _sanitize_text(text, self.max_chars)
        return _minimal_sanitize(text, self.max_chars)

    def _connect(self):
        if self.addr is None:
            self.addr = socket.getaddrinfo(self.host, self.port)[0][-1]
        raw = socket.socket()
        raw.settimeout(self.timeout)
        try:
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass
        raw.connect(self.addr)
        self.sock = raw

    def _close_http(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

    def _send(self, data):
        if hasattr(self.sock, "sendall"):
            self.sock.sendall(data)
        else:
            self.sock.write(data)

    def _build_request(self, text):
        payload = ujson.dumps({
            "text": text,
            "voice": self.voice,
            "lang": self.lang,
            "speed": self.speed,
        }).encode("utf-8")
        headers = (
            "POST /tts HTTP/1.1\r\n"
            "Host: " + self.host + ":" + str(self.port) + "\r\n"
            "Content-Type: application/json; charset=utf-8\r\n"
            "Accept: application/octet-stream\r\n"
            "Content-Length: " + str(len(payload)) + "\r\n"
            "Connection: close\r\n\r\n"
        ).encode("utf-8") + payload
        return headers

    def _ensure_timeout(self, text):
        """Keep the socket open long enough for the requested text length."""
        if len(text) > 1000:
            if self.timeout < LONG_TEXT_TIMEOUT:
                self.timeout = LONG_TEXT_TIMEOUT
        else:
            self.timeout = self.short_timeout
        if self.sock is not None:
            try:
                self.sock.settimeout(self.timeout)
            except Exception:
                pass

    def _fill_buf(self):
        if self.sock is None:
            return False
        data = None
        try:
            data = self.sock.recv(1024)
        except OSError as e:
            print("TTS: stream read failed:", e)
            self._eof = True
            return False
        if not data:
            self._eof = True
            return False
        self._eof = False
        self._buf += data
        return True

    def _readline(self):
        while True:
            idx = self._buf.find(b"\n")
            if idx >= 0:
                line = bytes(self._buf[:idx])
                self._buf = self._buf[idx + 1:]
                if line.endswith(b"\r"):
                    line = line[:-1]
                return line
            if not self._fill_buf():
                if self._buf:
                    line = bytes(self._buf)
                    self._buf = bytearray()
                    return line
                return b""

    def _process_data(self, data, sink=None, max_bytes=None):
        if self._carry:
            data = bytes(self._carry) + bytes(data)
            self._carry = bytearray()

        if sink is None:
            even = len(data) - (len(data) & 1)
            if even:
                if not self._audio_started:
                    self._audio_started = True
                self.i2s.write(data[:even])
            if len(data) > even:
                self._carry = bytearray(data[even:])
        else:
            if max_bytes is not None and len(sink) + len(data) > max_bytes:
                print("TTS: response too large")
                return False
            sink.extend(data)
        return True

    def _read_exact(self, n, sink=None, max_bytes=None):
        remaining = n
        while remaining > 0:
            if self._buf:
                take = min(len(self._buf), remaining)
                data = self._buf[:take]
                self._buf = self._buf[take:]
                remaining -= take
                if not self._process_data(data, sink, max_bytes):
                    return False
            else:
                to_read = min(CHUNK_SIZE, remaining)
                try:
                    nread = self.sock.recv_into(self._rx_mv[:to_read], to_read)
                except AttributeError:
                    try:
                        chunk = self.sock.recv(to_read)
                        nread = len(chunk)
                        if nread:
                            self._rx_buf[:nread] = chunk
                    except OSError as e:
                        print("TTS: stream read failed:", e)
                        return False
                except OSError as e:
                    print("TTS: stream read failed:", e)
                    return False

                if not nread:
                    print("TTS: stream ended early")
                    return False

                remaining -= nread
                if not self._process_data(self._rx_mv[:nread], sink, max_bytes):
                    return False

        return True

    def _flush_carry(self, sink=None):
        if self._carry:
            if sink is None:
                # Complete a possible odd final frame with one zero sample.
                self.i2s.write(self._carry + b"\x00")
            else:
                sink.extend(self._carry)
            self._carry = bytearray()

    def _read_chunked(self, sink=None, max_bytes=None):
        while True:
            size_line = self._readline()
            if not size_line:
                if self._eof:
                    print("TTS: chunked stream ended early")
                    self._close_http()
                    return False
                continue
            size_line = size_line.strip()
            if not size_line:
                continue
            size_part = size_line.split(b";", 1)[0]
            try:
                chunk_len = int(size_part, 16)
            except ValueError:
                print("TTS: bad chunk size:", repr(size_line[:32]))
                self._close_http()
                return False
            if chunk_len == 0:
                while True:
                    trailer = self._readline()
                    if not trailer or trailer == b"":
                        break
                self._flush_carry(sink)
                return True
            if not self._read_exact(chunk_len, sink, max_bytes):
                self._close_http()
                return False
            # Consume the mandatory trailing \r\n that terminates every HTTP chunk
            self._readline()

    def _read_and_play(self, sink=None, max_bytes=None):
        self._carry = bytearray()
        self._buf = bytearray()
        self._eof = False

        status_line = self._readline()
        if not status_line:
            print("TTS: connection closed before response")
            self._close_http()
            return False

        parts = status_line.split()
        if len(parts) < 2:
            print("TTS: malformed status line", repr(status_line[:80]))
            self._close_http()
            return False
        try:
            status = int(parts[1])
        except ValueError:
            print("TTS: non-numeric status line", repr(status_line[:80]))
            self._close_http()
            return False

        if status != 200:
            print("TTS: HTTP", status)
            self._close_http()
            return False

        content_length = -1
        content_type = b""
        chunked = False

        while True:
            line = self._readline()
            if not line or line == b"":
                break
            lower = line.lower()
            if b"transfer-encoding:" in lower and b"chunked" in lower:
                chunked = True
            elif b"content-length:" in lower:
                try:
                    content_length = int(line.split(b":", 1)[1].strip())
                except ValueError:
                    content_length = -1
            elif b"content-type:" in lower:
                content_type = line.split(b":", 1)[1].strip().lower()

        if b"octet-stream" not in content_type and b"audio/pcm" not in content_type:
            print("TTS: unexpected content-type", content_type[:80])
            self._close_http()
            return False

        if chunked:
            ok = self._read_chunked(sink, max_bytes)
        else:
            if content_length <= 0:
                print("TTS: empty audio response")
                self._close_http()
                return False
            if max_bytes is not None and content_length > max_bytes:
                print("TTS: response too large")
                self._close_http()
                return False
            ok = self._read_exact(content_length, sink, max_bytes)
            if ok:
                self._flush_carry(sink)

        if ok and sink is None:
            # Flush trailing silence so the last syllable is not cut off.
            self.i2s.write(bytearray(TRAILING_SILENCE))
        return ok

    def speak(self, text):
        """Speak text. Returns True only after the full response was played."""
        safe = self._sanitize(text)
        if not safe:
            print("TTS: nothing to speak after sanitising")
            return False
        if self.i2s is None:
            print("TTS: no I2S output")
            return False
        self._ensure_timeout(safe)

        request = self._build_request(safe)
        try:
            if self.sock is None:
                self._connect()
            self._send(request)
        except OSError:
            print("TTS: connection/write failed; retrying once")
            self._close_http()
            try:
                self._connect()
                self._send(request)
            except Exception as e:
                print("TTS: retry send failed:", e)
                self._close_http()
                return False
        except Exception as e:
            print("TTS error:", e)
            self._close_http()
            return False

        self._audio_started = False
        if self._read_and_play():
            self._close_http()
            return True

        # Failure before any audio: retry once with a fresh connection.
        if self._audio_started:
            print("TTS: audio started before failure; not retrying")
            self._close_http()
            return False

        print("TTS: playback failed before audio; retrying once")
        self._audio_started = False
        self._close_http()
        try:
            self._connect()
            self._send(request)
            if self._read_and_play():
                self._close_http()
                print("TTS: retry succeeded")
                return True
        except Exception as e:
            print("TTS: retry failed:", e)
        self._close_http()
        return False

    def fetch_pcm(self, text, max_bytes=256 * 1024):
        """Fetch TTS audio as bytes without writing to I2S."""
        safe = self._sanitize(text)
        if not safe:
            print("TTS: nothing to fetch after sanitising")
            return b""
        self._ensure_timeout(safe)

        if self.sock is None:
            self._connect()

        request = self._build_request(safe)
        try:
            self._send(request)
        except OSError:
            print("TTS: connection/write failed; retrying once")
            self._close_http()
            try:
                self._connect()
                self._send(request)
            except Exception as e:
                print("TTS: retry send failed:", e)
                self._close_http()
                return b""
        except Exception as e:
            print("TTS error:", e)
            self._close_http()
            return b""

        buf = bytearray()
        if not self._read_and_play(sink=buf, max_bytes=max_bytes):
            self._close_http()
            return b""
        self._close_http()
        return bytes(buf)

    def play_pcm(self, pcm):
        """Play precomputed raw 24 kHz/16-bit/mono PCM bytes."""
        if not pcm:
            return False
        if self.i2s is None:
            print("TTS: no I2S output")
            return False
        for i in range(0, len(pcm), CHUNK_SIZE):
            self.i2s.write(pcm[i:i + CHUNK_SIZE])
        return True

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None
        if self._owns_i2s and self.i2s is not None:
            try:
                self.i2s.deinit()
            except Exception:
                pass
            self.i2s = None
        self._owns_i2s = False
