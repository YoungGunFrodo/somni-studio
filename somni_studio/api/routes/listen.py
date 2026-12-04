"""Listening: the browser posts one utterance (16 kHz mono WAV) and gets the transcript back.

    POST /api/listen?mode=talk   push to talk: everything said is the message
    POST /api/listen?mode=wake   hands-free: only what follows the wake word ("Somni, ...")
"""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from ...speech.listen import MAX_WAV_BYTES, BadAudio, ListenUnavailable, split_wake_word
from ..state import Studio, get_studio

router = APIRouter(prefix="/api", tags=["listen"])
log = logging.getLogger(__name__)


@router.get("/listen")
async def listen_status(studio: Studio = Depends(get_studio)):
    return studio.listen.status()


@router.post("/listen")
async def listen(request: Request, mode: str = "talk", studio: Studio = Depends(get_studio)):
    if mode not in ("talk", "wake"):
        raise HTTPException(400, "mode must be talk or wake")
    if not studio.settings.listen.enabled:
        raise HTTPException(409, "listening is switched off (Voice tab)")
    if int(request.headers.get("content-length") or 0) > MAX_WAV_BYTES:
        raise HTTPException(413, "that recording is too long")
    audio = await request.body()
    if len(audio) > MAX_WAV_BYTES:
        raise HTTPException(413, "that recording is too long")
    try:
        voices = getattr(studio, "voices", None)
        if voices is not None and voices.active():
            # Whose voice, at the same time as the words (speech/voices.py, ~0.1 s per 1.5 s of speech).
            from ...speech.listen import read_wav

            def hear():
                try:
                    voices.hear(read_wav(audio))
                except Exception:
                    log.exception("telling the voice failed")
            text, _ = await asyncio.gather(asyncio.to_thread(studio.listen.transcribe, audio), asyncio.to_thread(hear))
        else:
            text = await asyncio.to_thread(studio.listen.transcribe, audio)
        heard = getattr(getattr(studio, "workspace", None), "heard", None)
        if heard is not None and text and studio.settings.workspace.enabled and studio.settings.workspace.tone:
            try:
                from ...speech.listen import read_wav
                await asyncio.to_thread(heard, read_wav(audio), text)
            except Exception:
                log.exception("reading the tone of voice failed")
    except BadAudio as exc:
        raise HTTPException(400, str(exc)) from None
    except ListenUnavailable as exc:
        raise HTTPException(409, str(exc)) from None
    if mode == "talk":
        log.info("heard (%s): %r", mode, text)
        return {"text": text, "heard_wake": False, "command": text}
    wake = split_wake_word(text, studio.settings.listen.wake_word)
    # Every utterance, and whether it began with the wake word (2026-11-24: "Somni, good afternoon" was recorded,
    # sent and transcribed, and nothing said why no answer came).
    log.info("heard (%s): %r -> %s", mode, text,
             f"wake word, command {wake.command!r}" if wake.heard else "no wake word")
    return {"text": text, "heard_wake": wake.heard, "command": wake.command if wake.heard else ""}
