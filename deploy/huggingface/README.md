---
title: Face + Speech AI API
emoji: 🎙️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Face + Speech AI API

Shared face + speech endpoints, all local/free models:

- Face detect / enroll / identify / verify / liveness (YuNet + SFace + MiniFASNet)
- Arabic speech recognition (faster-whisper, VAD on) and text-to-speech (Piper)
- Arabic text normalization + WER, combined identity check

Open `/` for the try-it page and `/apidocs/` for Swagger.
Source: https://github.com/medo-adel/face-api
