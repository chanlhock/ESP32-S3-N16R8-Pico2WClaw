"""
Pico2WClaw: A minimal agentic AI runtime for ESP32-S3 N16R8.
Runs MicroPython, connects to WiFi, calls an OpenAI-compatible LLM API,
executes tools (GPIO, sensors), and persists simple memory.
"""

# =============================================================================
# config.py — WiFi, LLM provider, and device settings
# =============================================================================

WIFI_SSID = "WIFI_SSID"
WIFI_PASSWORD = "WIFI_PASSWORD"

# Set the embedded microcontroller
#EMBEDDED_CHIP = "ESP32-S3 Super Mini"
EMBEDDED_CHIP = "ESP32-S3 N16R8"

# Set device GPIO pin connections
# For SSD1306 OLED display & buzzer
OLED_I2C_SDA = 8
OLED_I2C_SCL = 9
BUZZER_GPIO= 10
# For I2S to MAX98357A
I2S_BCLK = 5
I2S_LRC = 6
I2S_DIN = 7
# Note: I2S_SD must tie to 3.3V on the board
LED_PIN = 48  # Change to 38 if you have a v1.1 board

# LLM provider (OpenAhttp://192.168.0.25:11434/v1I-compatible endpoint)
# DeepSeek API (primary)
LLM_BASE_URL = "https://api.deepseek.com/v1"
LLM_API_KEY = "DEEPSEEK_API_KEY"
LLM_MODEL = "deepseek-chat"  # pick a small/fast model
LLM_DEEPSEEK_REASONING_EFFORT = "high"  # none/low/high/max

# Fallback LLM provider (used only when primary is unavailable)
LLM_FALLBACK_ENABLED = True
LLM_FALLBACK_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
LLM_FALLBACK_API_KEY = "GEMINI_API_KEY"
LLM_FALLBACK_MODEL = "gemini-3.5-flash-lite"
LLM_GEMINI_REASONING_EFFORT = "high"  # minimal/low/medium/high

# Exclusive provider switch: True = local Ollama only (DeepSeek/Gemini bypassed).
# False = DeepSeek primary + Gemini fallback as configured above.
LOCAL_OLLAMA_SERVER = True
LLM_OLLAMA_REASONING_EFFORT = "none"  # local Ollama only; reasoning disabled
LOCAL_OLLAMA_SERVER_ADDR = "http://192.168.0.25:11434/v1"

# Telegram bot (optional — leave TOKEN="" to disable)
TELEGRAM_BOT_TOKEN = ""
TELEGRAM_ALLOWED_USERS = []  # e.g. [123456789]

# Agent behaviour
AGENT_NAME = "Pico2WClaw"
SYSTEM_PROMPT = (
    "You are Pico2WClaw, a helpful embedded AI agent running on a ESP32 S3 N16R8. "
    "You can read/write GPIO pins, read sensors, execute MicroPython code, and remember things. "
    "Be concise. Use tools when needed."
)
MAX_CONTEXT_TOKENS = 4000  # keep small for 520 KB SRAM
MAX_RESPONSE_TOKENS = 512
TOOL_CALL_MAX_ROUNDS = 4    # safety cap per turn
MEMORY_MAX_SNIPPETS = 5
MEMORY_MAX_CHARS = 1500

# TTS backend and settings for serial CLI and Telegram replies.
# "kokoro" uses the local Kokoro server on the Mac (no cloud TTS key);
# "deepseek" uses the existing DeepSeek /v1/tools/tts endpoint.
TTS_BACKEND = "kokoro"
TTS_ENABLED = True
TTS_VOICE = "stella"          # DeepSeek voice (stella/tide); ignored by Kokoro
TTS_MAX_CHARS = 2000
TTS_TIMEOUT = 20             # DeepSeek short-replay timeout
TTS_LOCAL_HOST = "192.168.0.25"  # Mac running the Kokoro server
TTS_LOCAL_PORT = 8000
TTS_LOCAL_VOICE = "zf_xiaobei"  # Kokoro voice; check server.py for available voices
TTS_LOCAL_LANG = "cmn"      # zh or cmn for Mandarin
TTS_LOCAL_SPEED = 1.0
TTS_LOCAL_IBUF = 65536      # I2S DMA ring bytes (65536 ~ 1.37 s at 24 kHz/16-bit)
TTS_LOCAL_SHORT_TIMEOUT = 30  # fail fast for normal replies
TTS_LOCAL_TIMEOUT = 600       # long text: generation can take minutes

# Cron scheduler (interval-based monitoring -> Telegram)
CRON_ENABLED = True
CRON_TICK_MS = 1000
CRON_DEFAULT_CHAT_ID = None  # falls back to first TELEGRAM_ALLOWED_USERS entry
# WiFi recovery (non-blocking reconnect in main loop)
WIFI_RECONNECT_ENABLED = True
WIFI_RECONNECT_COOLDOWN_MS = 10000
WIFI_AUTO_SOFT_RESET_MS = 0  # 0 disables automatic soft reset after prolonged outage

# ------------------------------------------------------------
# Watchdog
# ------------------------------------------------------------
WATCHDOG_ENABLED = False
WATCHDOG_TIMEOUT_MS = 4000
WATCHDOG_FEED_INTERVAL_MS = 500
WATCHDOG_LOG_FILE = "/wdt.log"
WATCHDOG_LOG_MAX_LINES = 20

# Eyeballs (dual GC9A01 IPS) - separate low-priority thread.
# Set EYEBALL_ENABLE=False to leave the panels untouched and save boot RAM.
EYEBALL_ENABLE = True
EYEBALL_INTERVAL_S = 0.25      # seconds between emotion_status polls
EYEBALL_FPS = 8                 # active animation / transition frames per second
EYEBALL_STACK_BYTES = 24 * 1024

WDT = None
