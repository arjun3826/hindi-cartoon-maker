import argparse
import asyncio
import base64
import json
import os
import re
import subprocess
import urllib.parse
from datetime import timedelta

import edge_tts
import requests

# --- CONFIGURATION ---
# Image provider options:
#   "pollinations"        -> Uses gen.pollinations.ai with POLLINATIONS_KEY (model=flux)
#   "pollinations_legacy" -> Zero-key, zero-signup (caps at 768px; watermark cropped automatically)
#   "cloudflare"          -> Uses Cloudflare Workers AI (10,000 free neurons/day)
IMAGE_PROVIDER = os.getenv("IMAGE_PROVIDER", "pollinations")

POLLINATIONS_KEY = os.getenv("POLLINATIONS_KEY", "sk_xVDvqftzB8feaoesaVNow2OYLUz8paNQ")
CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID", "YOUR_CLOUDFLARE_ACCOUNT_ID")
CF_API_TOKEN = os.getenv("CF_API_TOKEN", "YOUR_CLOUDFLARE_API_TOKEN")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:2b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")

VOICE = "hi-IN-MadhurNeural"  # Use "hi-IN-SwaraNeural" for female voice
ART_STYLE = "3D Pixar-style Indian animation, vibrant colors, cinematic lighting, expressive faces, no text"
BGM_FILE = "bgm.mp3"  # Optional royalty-free background track in project folder

# Vertical 9:16 for YouTube Shorts (use 1280, 720 for long-form 16:9)
WIDTH, HEIGHT = 720, 1280


def _extract_scenes(raw: object) -> list[dict]:
    """Normalize Ollama JSON output into a list of scene dicts."""
    if isinstance(raw, list):
        return [s for s in raw if isinstance(s, dict) and "hindi_text" in s and "scene_prompt" in s]
    if isinstance(raw, dict):
        if "hindi_text" in raw and "scene_prompt" in raw:
            return [raw]
        for value in raw.values():
            if isinstance(value, list):
                valid = [s for s in value if isinstance(s, dict) and "hindi_text" in s and "scene_prompt" in s]
                if valid:
                    return valid
            elif isinstance(value, dict):
                nested = _extract_scenes(value)
                if nested:
                    return nested
    return []


def generate_story_package(topic: str, retries: int = 3) -> dict:
    """Generate character sheet, 6-scene Hindi story, and YouTube metadata via local Ollama."""
    prompt = f"""
Write a short 6-scene Hindi moral/suspense story about: {topic}.
Return ONLY valid JSON matching this exact structure:
{{
  "character_sheet": "1-sentence English visual description of the exact main character(s) for this story (age, clothes, appearance) so every scene matches the story.",
  "title": "Catchy Hindi YouTube Shorts title with 1-2 emojis and #shorts",
  "description": "2-3 engaging lines in Hindi summarizing the story + #HindiStories #Shorts #AryanToonTales",
  "scenes": [
    {{
      "hindi_text": "1-2 short, engaging sentences strictly in pure Hindi Devanagari script only (no English or Latin letters).",
      "scene_prompt": "English visual description of this scene's action, emotion, camera angle, and setting matching the hindi_text (no text in image)."
    }}
  ]
}}
"""
    print(f"Generating story & character sheet with Ollama ({OLLAMA_MODEL})...")
    scenes: list[dict] = []
    raw: dict = {}

    for attempt in range(1, retries + 1):
        res = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "format": "json",
                "stream": True,
                "think": False,
                "options": {"num_predict": 1600},
            },
            stream=True,
            timeout=300,
        )
        res.raise_for_status()
        chunks = []
        for line in res.iter_lines(decode_unicode=True):
            if not line:
                continue
            part = json.loads(line)
            if "response" in part:
                chunks.append(part["response"])
            if part.get("done"):
                break
        parsed = json.loads("".join(chunks))
        raw = parsed if isinstance(parsed, dict) else {}
        scenes = _extract_scenes(parsed)
        has_latin = any(re.search(r"[A-Za-z]", s.get("hindi_text", "")) for s in scenes)
        if len(scenes) >= 4 and not has_latin:
            print(f"Generated {len(scenes)} scenes.")
            return {
                "character_sheet": raw.get("character_sheet", "").strip(),
                "title": raw.get("title", "").strip(),
                "description": raw.get("description", "").strip(),
                "scenes": scenes,
            }
        print(f"Attempt {attempt}: got {len(scenes)} scenes (latin={has_latin}), retrying...")

    if scenes:
        print(f"Using {len(scenes)} scenes after retries.")
        return {
            "character_sheet": raw.get("character_sheet", "").strip(),
            "title": raw.get("title", "").strip(),
            "description": raw.get("description", "").strip(),
            "scenes": scenes,
        }
    raise RuntimeError("Ollama did not return valid scene objects.")


def _format_srt_time(td: timedelta) -> str:
    """Format timedelta as SRT timestamp HH:MM:SS,mmm."""
    total_ms = max(0, int(td.total_seconds() * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


def _cues_to_grouped_srt(cues: list, words_per_caption: int = 4) -> str:
    """Group word/sentence cues into readable multi-word SRT captions."""
    blocks = []
    for i in range(0, len(cues), words_per_caption):
        group = cues[i : i + words_per_caption]
        start = _format_srt_time(group[0].start)
        end = _format_srt_time(group[-1].end)
        text = " ".join(c.content.strip() for c in group if c.content.strip())
        if text:
            blocks.append(f"{len(blocks) + 1}\n{start} --> {end}\n{text}\n")
    return "\n".join(blocks)


def _get_audio_duration(mp3_path: str) -> float:
    """Return audio duration in seconds using ffprobe."""
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp3_path],
        text=True,
    ).strip()
    return float(out)


async def generate_audio_and_srt(text: str, out_mp3: str, out_srt: str, retries: int = 3) -> None:
    """Generate Hindi narration MP3 and matching SRT captions via Edge-TTS."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Scene hindi_text is empty.")

    voices = [VOICE, VOICE, "en-IN-PrabhatNeural"]
    for attempt in range(1, retries + 1):
        try:
            communicate = edge_tts.Communicate(text=clean_text, voice=voices[attempt - 1], rate="+5%")
            submaker = edge_tts.SubMaker()
            with open(out_mp3, "wb") as audio_file:
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        audio_file.write(chunk["data"])
                    elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                        submaker.feed(chunk)

            srt_text = _cues_to_grouped_srt(submaker.cues, words_per_caption=4)
            if not srt_text.strip():
                dur = _get_audio_duration(out_mp3)
                end_ts = _format_srt_time(timedelta(seconds=dur))
                srt_text = f"1\n00:00:00,000 --> {end_ts}\n{clean_text}\n"

            with open(out_srt, "w", encoding="utf-8") as srt_file:
                srt_file.write(srt_text)
            return
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Edge-TTS failed for text {clean_text!r}: {exc}") from exc
            await asyncio.sleep(2 * attempt)


def generate_image(scene_prompt: str, character_sheet: str, out_img: str, seed: int = 42) -> None:
    """Generate a cartoon scene image matching the story's characters and art style."""
    parts = [ART_STYLE]
    if character_sheet:
        parts.append(character_sheet)
    parts.append(scene_prompt)
    full_prompt = ", ".join(parts)

    if IMAGE_PROVIDER == "pollinations":
        encoded = urllib.parse.quote(full_prompt)
        url = (
            f"https://gen.pollinations.ai/image/{encoded}"
            f"?model=flux&width={WIDTH}&height={HEIGHT}&seed={seed}&nologo=true&key={POLLINATIONS_KEY}"
        )
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        with open(out_img, "wb") as f:
            f.write(r.content)
    elif IMAGE_PROVIDER == "cloudflare":
        url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell"
        headers = {"Authorization": f"Bearer {CF_API_TOKEN}"}
        r = requests.post(url, headers=headers, json={"prompt": full_prompt, "seed": seed}, timeout=90)
        r.raise_for_status()
        img_bytes = base64.b64decode(r.json()["result"]["image"])
        with open(out_img, "wb") as f:
            f.write(img_bytes)
    else:
        encoded = urllib.parse.quote(full_prompt)
        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width=768&height=1280&seed={seed}&nologo=true"
        )
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        with open(out_img, "wb") as f:
            f.write(r.content)


def _build_vf_filter(scene_idx: int, srt_rel_path: str) -> str:
    """Build FFmpeg video filter with varied camera motion and Shorts-safe Hindi captions."""
    crop_prefix = "crop=in_w:in_h-60:0:0," if IMAGE_PROVIDER == "pollinations_legacy" else ""
    motion_mode = scene_idx % 4

    if motion_mode == 1:
        # Smooth zoom in
        zoom_expr = "z='min(zoom+0.0012,1.15)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif motion_mode == 2:
        # Smooth zoom out
        zoom_expr = "z='if(lte(zoom,1.0),1.15,max(1.0,zoom-0.0012))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif motion_mode == 3:
        # Gentle pan left to right
        zoom_expr = "z='1.10':x='min(iw-iw/zoom,on*0.8)':y='ih/2-(ih/zoom/2)'"
    else:
        # Gentle pan right to left
        zoom_expr = "z='1.10':x='max(0,(iw-iw/zoom)-on*0.8)':y='ih/2-(ih/zoom/2)'"

    subtitle_style = (
        "FontName=Nirmala UI,FontSize=14,Bold=1,"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H80000000,"
        "BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=55"
    )
    return (
        f"{crop_prefix}scale={WIDTH*2}:{HEIGHT*2},"
        f"zoompan={zoom_expr}:d=1:s={WIDTH}x{HEIGHT}:fps=30,"
        f"subtitles={srt_rel_path}:force_style='{subtitle_style}'"
    )


def build_video(story_pkg: dict, output_file: str = "final_hindi_story.mp4") -> None:
    """Render each scene with TTS, captions, varied motion, optional BGM, and save metadata."""
    os.makedirs("build", exist_ok=True)
    scenes = story_pkg["scenes"]
    character_sheet = story_pkg.get("character_sheet", "")
    if character_sheet:
        print(f"Character sheet: {character_sheet}")

    clip_files = []
    for idx, scene in enumerate(scenes, start=1):
        mp3_path = f"build/scene_{idx}.mp3"
        srt_path = f"build/scene_{idx}.srt"
        img_path = f"build/scene_{idx}.jpg"
        clip_path = f"build/clip_{idx}.mp4"

        print(f"Generating Scene {idx}/{len(scenes)}...")
        asyncio.run(generate_audio_and_srt(scene["hindi_text"], mp3_path, srt_path))
        generate_image(scene["scene_prompt"], character_sheet, img_path, seed=100 + idx)

        vf_filter = _build_vf_filter(idx, srt_path)
        cmd = [
            "ffmpeg", "-y",
            "-loop", "1", "-i", img_path,
            "-i", mp3_path,
            "-vf", vf_filter,
            "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            clip_path,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clip_files.append(clip_path)

    list_txt = "build/clips.txt"
    with open(list_txt, "w", encoding="utf-8") as f:
        for c in clip_files:
            safe_path = os.path.abspath(c).replace("\\", "/")
            f.write(f"file '{safe_path}'\n")

    if os.path.exists(BGM_FILE):
        raw_concat = "build/raw_concat.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_txt, "-c", "copy", raw_concat],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", raw_concat,
                "-stream_loop", "-1", "-i", BGM_FILE,
                "-filter_complex", "[1:a]volume=0.12[bgm];[0:a][bgm]amix=inputs=2:duration=first[aout]",
                "-map", "0:v", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                output_file,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_txt, "-c", "copy", output_file],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    meta_file = os.path.splitext(output_file)[0] + ".txt"
    with open(meta_file, "w", encoding="utf-8") as f:
        f.write(f"TITLE:\n{story_pkg.get('title', '')}\n\n")
        f.write(f"DESCRIPTION:\n{story_pkg.get('description', '')}\n\n")
        f.write(f"CHARACTERS:\n{character_sheet}\n")

    print(f"Done! Saved to {output_file} (metadata: {meta_file})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a Hindi cartoon story video.")
    parser.add_argument(
        "--topic",
        default="एक ईमानदार लकड़हारा और जादुई कुल्हाड़ी",
        help="Hindi or English story topic",
    )
    parser.add_argument(
        "--json",
        default="",
        help="Optional path to a custom story JSON file (skips Ollama)",
    )
    parser.add_argument(
        "--out",
        default="final_hindi_story.mp4",
        help="Output MP4 filename",
    )
    args = parser.parse_args()

    if args.json:
        with open(args.json, "r", encoding="utf-8") as f:
            story_pkg = json.load(f)
    else:
        story_pkg = generate_story_package(args.topic)
    build_video(story_pkg, output_file=args.out)
