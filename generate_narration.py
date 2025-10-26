#!/usr/bin/env python3
"""Generate narration audio from SRT file using Google TTS."""

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from gtts import gTTS
from pydub import AudioSegment


@dataclass
class SRTSegment:
    index: int
    display_text: str
    tts_text: str


def parse_srt(srt_path: str) -> list[SRTSegment]:
    """Parse SRT file into segments retaining display formatting."""
    with open(srt_path, 'r', encoding='utf-8') as f:
        content = f.read()

    blocks = re.split(r'\n\n+', content.strip())

    segments: list[SRTSegment] = []
    for block in blocks:
        lines = block.split('\n')
        if len(lines) < 3:
            continue

        try:
            index = int(lines[0].strip())
        except ValueError:
            continue

        display_text = '\n'.join(lines[2:]).strip()
        if not display_text:
            continue

        tts_text = ' '.join(part.strip() for part in lines[2:]).strip()
        if not tts_text:
            continue

        segments.append(SRTSegment(index=index, display_text=display_text, tts_text=tts_text))

    return segments

def _time_stretch(input_path: Path, output_path: Path, speed: float) -> None:
    """Time-stretch audio with ffmpeg while preserving pitch."""
    if speed <= 0:
        raise ValueError("Speed factor must be positive")

    filters = []
    remaining = speed
    # ffmpeg's atempo accepts factors between 0.5 and 2.0; chain if needed.
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining *= 2.0
    filters.append(f"atempo={remaining:.6f}")

    filter_arg = ",".join(filters)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-filter:a",
            filter_arg,
            str(output_path),
        ],
        check=True,
    )


def _format_srt_time(ms: int) -> str:
    hours, remainder = divmod(ms // 1000, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = ms % 1000
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def generate_narration(
    srt_path: str,
    output_path: str,
    pace_multiplier: float = 1.02,
    gap_ms: int = 250,
    lead_in_ms: int = 400,
    tail_out_ms: int = 400,
) -> None:
    """Generate narration audio at a natural pace and update subtitle timings."""
    segments = parse_srt(srt_path)

    if not segments:
        raise ValueError("No segments found in SRT file")

    combined = AudioSegment.silent(duration=lead_in_ms)
    current_time_ms = lead_in_ms
    updated_entries: list[tuple[int, int, int, str]] = []

    for i, segment in enumerate(segments, start=1):
        print(f"Generating segment {i}: {segment.tts_text[:50]}...")

        tts = gTTS(segment.tts_text, lang='en', tld='com')

        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp:
            tts.save(tmp.name)
            tmp_path = tmp.name

        try:
            tmp_file = Path(tmp_path)
            audio = AudioSegment.from_file(tmp_file)
            natural_duration = len(audio)
            target_duration = max(int(natural_duration * pace_multiplier), natural_duration)

            if len(audio) > target_duration:
                speed = len(audio) / target_duration
                with tempfile.NamedTemporaryFile(suffix=tmp_file.suffix, delete=False) as stretched:
                    stretched_path = Path(stretched.name)
                try:
                    _time_stretch(tmp_file, stretched_path, speed)
                    audio = AudioSegment.from_file(stretched_path)
                finally:
                    os.unlink(stretched_path)
            elif len(audio) < target_duration:
                padding = AudioSegment.silent(duration=target_duration - len(audio))
                audio += padding

            start_ms = current_time_ms
            combined += audio
            end_ms = start_ms + len(audio)
            updated_entries.append((segment.index, start_ms, end_ms, segment.display_text))

            current_time_ms = end_ms
            if i < len(segments):
                combined += AudioSegment.silent(duration=gap_ms)
                current_time_ms += gap_ms
        finally:
            os.unlink(tmp_path)

    if tail_out_ms > 0:
        combined += AudioSegment.silent(duration=tail_out_ms)
        current_time_ms += tail_out_ms

    combined.export(output_path, format='wav')
    print(f"Narration saved to {output_path} ({len(combined)/1000:.2f}s)")

    srt_lines: list[str] = []
    for index, start_ms, end_ms, text in updated_entries:
        srt_lines.append(str(index))
        srt_lines.append(f"{_format_srt_time(start_ms)} --> {_format_srt_time(end_ms)}")
        srt_lines.append(text)
        srt_lines.append("")

    Path(srt_path).write_text('\n'.join(srt_lines).strip() + '\n', encoding='utf-8')
    print(f"Updated subtitle timings written to {srt_path}")

if __name__ == '__main__':
    srt_file = 'narration/mmd_voiceover_en.srt'
    output_file = 'narration/mmd_narration.wav'
    generate_narration(srt_file, output_file)
