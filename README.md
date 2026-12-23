# :mouse: ESP32-S3-N16R8-Pico2WClaw

# Welcome to Pico2WClaw

<p align="center">
 <img src="resources/pico2wclaw-logo.png" width="400">
</p>

<p align="center">
<i>Embedded AI agent is useful when you give it the right SKILLS.</i><br><br>
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;
&nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; ― Bernard Chan
</p> 

## Table of Contents
- [Description](#scroll-description)
- [Development Platform](#computer-development-platform)
- [Software Development](#floppy_disk-software-development)
- [Platform Tested](#iphone-platform-tested)
- [Screenshots](#film_strip-screenshots)
- [Chronology of Development Events](#hourglass_flowing_sand-chronology-of-development-events)
- [Incomplete Todo Tasks](#plate_with_cutlery-incomplete-todo-tasks)
- [Buy Me a Coffee](#coffee-buy-me-a-coffee)
- [License](#page_with_curl-license)
- [Feedback and Suggestions](#speech_balloon-feedback-and-suggestions)

## :scroll: Description
This is the repository for an agentic autonomous embedded AI agent Pico2WClaw that runs on an ESP32-S3 N16R8. \
The Micropython program runs on ESP32-S3 N16R8. \
It is called Pico2WClaw. 

It takes in prompt from Telegram bot and then sent to Deepseek LLM through API, the response from Deepseek LLM will call up tools on the device to turn on GPIO, read ADC from sensors connected to ESP32-S3 N16R8 and also write code to execute on the microcontroller. 🤭 \
I have ported from Raspberry Pi Pico 2 W's Pico2WClaw to ESP32-S3 N16R8.

More detail information about the original Pico2WClaw can be found at:
https://github.com/chanlhock/Pico2WClaw

## :computer: Development Platform
I have tested on ESP32-S3 N16R8 running Thonny.

## :floppy_disk: Software Development:

On ESP32-S3 N16R8, the Micropython code would run an autonomous Agentic AI which:
- pin assigned below:
	 - GPIO8 -> SDA (SSD1306 OLED)
	 - GPIO9 -> SCL (SSD1306 OLED)
	 - GPIO48 (Onboard LED)
	 - GPIO10 (Buzzer)
  - GPIO2 (DHT11)
  - GPIO5 (BCLK MAX98357A)
  - GPIO6 (LRC MAX98357A)
  - GPIO7 (DIN MAX98357A)
  - MAX98357A SD must tie to 3.3V on the board
- communicate with MacBook Air 2017 through Thonny serial CLI.
- Accepts command from Telegram bot to turn ON or OFF onboard LED and do other stuffs
- OLED SSD1306 8 lines display setable through Telegram bot message to LLM
- Agent primary LLM uses DeepSeek LLM model, fallback is Gemini LLM.
- LLM response voice playback uses either local server Kokoro TTS or DeepSeek TTS.
- TTS can be set to false in config.py file or through serial cli and Telegram command.

Pico2WClaw Agentic Agent Hardware Schematic Diagram:
<p float="left">
  <img src="resources/esp32pico2wclaw-schematic-diagram.jpg" width="600" />
</p>

Pico2WClaw Agentic Agent Block Diagram:
<p float="left">
  <img src="resources/pico2wclaw-block-diagram.jpg" width="600" />
</p>

## :iphone: Platform tested:
I have tested my code on:
- MacBook Air 2017 with Sequioa MacOS running Thonny with ESP32-S3 N16R8.

## :film_strip: Screenshots
ESP32-S3 N16R8 board running Pico2WClaw Agentic Agent.
<p float="left">
  <img src="resources/esp32pico2wclaw-board.jpg" width="600" />
</p>

## :hourglass_flowing_sand: Chronology of Development Events
- 23rd Dec 2026: Ported Pico2WClaw to an ESP32-S3 N16R8. Quite an easy port only need to remap oled, dht11, on-board led & buzzer to different GPIOs.

## :plate_with_cutlery: Incomplete Todo Tasks
- [ ] Explored streaming chunk on data from kokoro tts server to ESP32-S3 N16R8. Trying to cut down latency of TTS response.

## :coffee: Buy Me a Coffee
If you appreciate my work, do support me by...<br>
<a href="https://www.buymeacoffee.com/chanlhock" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/default-yellow.png" alt="Buy Me A Coffee" height="41" width="174"></a>

## :page_with_curl: License
```
This program is licensed under the GNU General Public License v3.0 
Permissions of this strong copyleft license are conditioned on making  
available complete source code of licensed works and modifications,  
which include larger works using a licensed work, under the same  
license. Copyright and license notices must be preserved. Contributors  
provide an express grant of patent rights.
```
See the [GNU General Public License](LICENSE) for more details.

## :speech_balloon: Feedback and Suggestions
For any feedback or suggestions, feel free to contact me via email:\
:email: chanlhock@gmail.com :mouse:

