"""
services/voice_service.py
Improved STT / TTS Pipeline — Whisper + Edge TTS
Kannada Disaster Management AI System
"""

import asyncio
import logging
import os
import uuid
import hashlib
from pathlib import Path
from typing import Optional, Tuple

import edge_tts
from faster_whisper import WhisperModel

from config import WHISPER_MODEL_SIZE, TTS_VOICE, AUDIO_DIR

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Whisper Model (loaded once)
# ─────────────────────────────────────────────────────────────────────────────

logger.info(f"Loading Whisper model ({WHISPER_MODEL_SIZE})...")
try:
    _whisper = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
    logger.info("Whisper model loaded ✓")
    _whisper_available = True
except Exception as e:
    logger.error(f"Whisper load failed: {e}")
    _whisper = None
    _whisper_available = False

# Minimum confidence threshold for Whisper segments
MIN_SEGMENT_CONFIDENCE = -1.0   # Whisper log-prob (higher is better; -1.0 is lenient)
MIN_TRANSCRIPT_CHARS = 3


# ─────────────────────────────────────────────────────────────────────────────
# Audio Format Conversion (webm → wav via pydub)
# ─────────────────────────────────────────────────────────────────────────────

def _convert_to_wav(input_path: str, output_path: str) -> bool:
    """Convert any audio format to 16kHz mono WAV for Whisper."""
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_file(input_path)
        audio = audio.set_frame_rate(16000).set_channels(1)
        audio.export(output_path, format="wav")
        return True
    except Exception as e:
        logger.warning(f"Audio conversion failed: {e} — using original file")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# STT: Speech → Text
# ─────────────────────────────────────────────────────────────────────────────

def speech_to_text(audio_file: str) -> Tuple[str, float]:
    """
    Transcribe audio to Kannada text using Whisper.

    Args:
        audio_file: Path to uploaded audio file

    Returns:
        (transcript_text, confidence_score 0-1)
    """
    if not _whisper_available:
        logger.error("Whisper model unavailable")
        return "", 0.0

    # Try converting to WAV for better compatibility
    wav_path = str(AUDIO_DIR / f"tmp_{uuid.uuid4().hex}.wav")
    converted = _convert_to_wav(audio_file, wav_path)
    process_path = wav_path if converted else audio_file

    try:
        segments, info = _whisper.transcribe(
            process_path,
            language="kn",
            task="transcribe",
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
        )

        # Filter segments by confidence threshold
        valid_segments = []
        confidence_sum = 0.0
        seg_count = 0

        for seg in segments:
            avg_logprob = getattr(seg, "avg_logprob", -0.5)
            if avg_logprob >= MIN_SEGMENT_CONFIDENCE:
                valid_segments.append(seg.text)
                confidence_sum += avg_logprob
                seg_count += 1
            else:
                logger.debug(f"Low-confidence segment skipped: logprob={avg_logprob:.2f}")

        transcript = " ".join(valid_segments).strip()

        # Confidence: normalize avg log-prob to 0-1 range roughly
        avg_conf = (confidence_sum / seg_count) if seg_count > 0 else -1.0
        confidence = max(0.0, min(1.0, (avg_conf + 1.0)))  # rough normalization

        if len(transcript) < MIN_TRANSCRIPT_CHARS:
            logger.warning(f"Transcript too short: '{transcript}'")
            return "", 0.0

        logger.info(f"STT result: '{transcript[:80]}...' (conf={confidence:.2f})")
        return transcript, round(confidence, 2)

    except Exception as e:
        logger.error(f"Whisper transcription error: {e}")
        return "", 0.0
    finally:
        # Clean up temp WAV file
        if converted and os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# TTS: Text → Speech (UUID filename, non-blocking)
# ─────────────────────────────────────────────────────────────────────────────

async def _synthesize_async(text: str, output_path: str) -> None:
    """Async TTS using Edge TTS."""
    communicate = edge_tts.Communicate(text, voice=TTS_VOICE)
    await communicate.save(output_path)


def synthesize_speech(text: str) -> Optional[str]:
    """
    Generate TTS audio for given Kannada text.
    Uses MD5 caching to reuse identical audio transcripts,
    dramatically reducing latency to 0ms on hits and saving bandwidth.

    Returns:
        URL path to audio file (e.g. "/static/audio/abc123.mp3")
        or None on failure.
    """
    if not text or not text.strip():
        return None

    # Compute MD5 hash to check if audio exists in local hot storage cache
    text_hash = hashlib.md5(text.encode("utf-8")).hexdigest()
    filename = f"{text_hash}.mp3"
    output_path = AUDIO_DIR / filename

    if output_path.exists():
        audio_url = f"/static/audio/{filename}"
        logger.info(f"TTS Cache Hit (0ms): {audio_url}")
        # Touch file to update modification timestamp (keeping it hot for cleanup daemon)
        try:
            os.utime(output_path, None)
        except Exception:
            pass
        return audio_url

    try:
        import threading

        def run_in_thread():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(_synthesize_async(text, str(output_path)))
            finally:
                loop.close()

        thread = threading.Thread(target=run_in_thread)
        thread.start()
        thread.join()

        if output_path.exists():
            audio_url = f"/static/audio/{filename}"
            logger.info(f"TTS Cache Miss — Generated: {audio_url}")
            return audio_url
        else:
            logger.error("TTS output file was not created")
            return None

    except Exception as e:
        logger.error(f"TTS synthesis error: {e}")
        return None


def start_audio_cleanup_daemon():
    """
    Start a background daemon thread that periodically deletes temporary audio files.
    Deletes files older than 24 hours to prevent disk space exhaustion.
    """
    import threading
    import time

    def cleanup_loop():
        logger.info("Background audio cleanup daemon started ✓")
        while True:
            try:
                now = time.time()
                # 86400 seconds = 24 hours
                cutoff = now - 86400
                count = 0
                if AUDIO_DIR.exists():
                    for f in AUDIO_DIR.glob("*"):
                        if f.is_file() and f.suffix.lower() in (".mp3", ".wav", ".webm"):
                            if f.stat().st_mtime < cutoff:
                                try:
                                    f.unlink()
                                    count += 1
                                except Exception:
                                    pass
                if count > 0:
                    logger.info(f"Cleaned up {count} expired temporary EOC audio files.")
            except Exception as e:
                logger.error(f"Error in audio cleanup sweep: {e}")
            # Run check every 30 minutes
            time.sleep(1800)

    thread = threading.Thread(target=cleanup_loop, daemon=True)
    thread.start()
