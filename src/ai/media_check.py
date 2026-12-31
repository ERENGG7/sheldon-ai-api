"""Inspect PDF and audiovisual uploads in a short-lived process with no network inputs."""

import sys
from io import BytesIO

import av
import pikepdf

MAX_PAGES = 100
MAX_AUDIO_SECONDS = 120
MAX_VIDEO_SECONDS = 60
MAX_FRAME_PIXELS = 1920 * 1080


def check_pdf(raw: bytes) -> str:
    """Require a readable, unencrypted PDF with a bounded page tree and no embedded files."""
    if not raw.startswith(b"%PDF-") or not raw.rstrip().endswith(b"%%EOF"):
        return "invalid_pdf"
    with pikepdf.Pdf.open(BytesIO(raw), attempt_recovery=False) as pdf:
        if pdf.is_encrypted or pdf.attachments or "/OpenAction" in pdf.Root:
            return "unsupported_pdf"
        if len(pdf.pages) > MAX_PAGES:
            return "pdf_too_large"
        if not pdf.pages or pdf.get_warnings():
            return "invalid_pdf"
    return "ok"


def check_streams(raw: bytes, mime: str) -> str:
    """Check the container and actual tracks, then measure their decoded timeline."""
    kind = {"audio/wav": "wav", "audio/mpeg": "mp3", "video/mp4": "mp4"}[mime]
    video = kind == "mp4"
    limit = MAX_VIDEO_SECONDS if video else MAX_AUDIO_SECONDS
    if video and (raw[4:8] != b"ftyp" or raw[8:12] not in (
        b"isom", b"iso2", b"iso4", b"iso5", b"iso6", b"mp41", b"mp42", b"avc1",
    )):
        return "invalid_media"
    if kind == "wav" and (
        raw[:4] != b"RIFF" or raw[8:12] != b"WAVE"
        or int.from_bytes(raw[4:8], "little") + 8 != len(raw)
    ):
        return "invalid_media"
    if kind == "mp3" and not (
        raw.startswith(b"ID3") or (len(raw) >= 2 and raw[0] == 255 and raw[1] & 224 == 224)
    ):
        return "invalid_media"

    # Select a demuxer explicitly and deny external protocols even for embedded references.
    with av.open(BytesIO(raw), mode="r", format=kind, options={"protocol_whitelist": "pipe"}) as media:
        audio_tracks = media.streams.audio
        video_tracks = media.streams.video
        if (
            len(video_tracks) != int(video)
            or len(audio_tracks) not in ((0, 1) if video else (1,))
            or len(media.streams) != len(video_tracks) + len(audio_tracks)
        ):
            return "unsupported_track"
        if media.duration is None or media.duration <= 0:
            return "invalid_media"
        if media.duration > limit * av.time_base:
            return "media_too_long"
        if audio_tracks:
            audio = audio_tracks[0].codec_context
            allowed = {
                "wav": {"pcm_u8", "pcm_s16le", "pcm_s24le", "pcm_s32le"},
                "mp3": {"mp3", "mp3float"},
                "mp4": {"aac"},
            }
            if audio.name not in allowed[kind] or audio.channels not in (1, 2):
                return "unsupported_track"
            if not 8000 <= audio.sample_rate <= 96000:
                return "unsupported_track"
        if video:
            codec = video_tracks[0].codec_context
            if codec.name != "h264":
                return "unsupported_track"
            if not 0 < codec.width * codec.height <= MAX_FRAME_PIXELS:
                return "video_too_large"
            codec.thread_count = 2
            codec.options = {"max_pixels": str(MAX_FRAME_PIXELS), "err_detect": "explode"}

        samples = frames = 0
        # Container durations can be inaccurate. Count audio samples and check frame
        # timestamps as well. Limit total decoded frames independently of duration.
        for frame in media.decode():
            if frame.is_corrupt or frame.pts is None or frame.time_base is None:
                return "invalid_media"
            if isinstance(frame, av.AudioFrame):
                samples += frame.samples
                # A final AAC packet may include padding beyond the MP4 edit list.
                padding = 1024 if video else 0
                if samples > limit * frame.sample_rate + padding:
                    return "media_too_long"
            elif isinstance(frame, av.VideoFrame):
                frames += 1
                if frames > 3600 or frame.width * frame.height > MAX_FRAME_PIXELS:
                    return "video_too_large"
                if frame.pts < 0 or (frame.pts + max(1, frame.duration)) * frame.time_base > limit:
                    return "media_too_long"
        if (video and not frames) or (audio_tracks and not samples):
            return "invalid_media"
    return "ok"


def inspect_media(raw: bytes, mime: str) -> str:
    """Return a short verdict and keep parser diagnostics out of the API response."""
    try:
        if mime == "application/pdf":
            return check_pdf(raw)
        return check_streams(raw, mime)
    except pikepdf.PasswordError:
        return "unsupported_pdf"
    except (ValueError, OSError, EOFError, OverflowError, av.FFmpegError, pikepdf.PdfError):
        return "invalid_pdf" if mime == "application/pdf" else "invalid_media"


if __name__ == "__main__":
    print(inspect_media(sys.stdin.buffer.read(), sys.argv[1]))
