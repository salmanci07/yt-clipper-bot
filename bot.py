import os
import asyncio
import logging
import json
import re
import tempfile
import subprocess
from pathlib import Path

from telegram import Update
from telegram.ext import (
    Application, CommandHandler, MessageHandler,
    ContextTypes, filters
)
from telegram.constants import ParseMode

import yt_dlp
import whisper
import google.generativeai as genai
from dotenv import load_dotenv

# ─── تشغيل البيئة والإعدادات ────────────────────────────────
load_dotenv()

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO
)
log = logging.getLogger(__name__)

TELEGRAM_TOKEN   = os.environ["TELEGRAM_TOKEN"]
GEMINI_KEY       = os.environ["GEMINI_API_KEY"]
CLIPS_COUNT      = int(os.environ.get("CLIPS_COUNT", "10"))
WHISPER_MODEL    = os.environ.get("WHISPER_MODEL", "base")   
MAX_VIDEO_SECS   = int(os.environ.get("MAX_VIDEO_SECS", "3600"))  

# إعداد جيميناي بالمفتاح الجديد
genai.configure(api_key=GEMINI_KEY)

# ─── Helpers ────────────────────────────────────────────────

def is_youtube_url(text: str) -> bool:
    pattern = r"(https?://)?(www\.)?(youtube\.com|youtu\.be)/.+"
    return bool(re.match(pattern, text.strip()))

def format_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

# ─── تحميل وقص وتحليل الفيديوهات ─────────────────────────

def download_video(url: str, output_dir: str) -> tuple[str, dict]:
    ydl_opts = {
        "format": "bestvideo[height<=720]+bestaudio/best[height<=720]/best",
        "outtmpl": os.path.join(output_dir, "video.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "merge_output_format": "mp4",
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
        if not filename.endswith(".mp4"):
            mp4_path = os.path.join(output_dir, "video.mp4")
            if os.path.exists(mp4_path):
                filename = mp4_path
        return filename, info

def transcribe_video(video_path: str) -> list[dict]:
    model = whisper.load_model(WHISPER_MODEL)
    result = model.transcribe(video_path, verbose=False)
    segments = []
    for seg in result.get("segments", []):
        segments.append({
            "start": round(seg["start"], 2),
            "end":   round(seg["end"],   2),
            "text":  seg["text"].strip()
        })
    return segments

def pick_best_moments(segments: list[dict], title: str, duration: float) -> list[dict]:
    transcript_text = "\n".join(
        f"[{format_time(s['start'])} → {format_time(s['end'])}] {s['text']}"
        for s in segments
    )

    prompt = f"""You are a professional video editor AI. Your job is to find the {CLIPS_COUNT} most interesting, 
valuable, or viral-worthy moments in a video.

Video title: {title}
Video duration: {format_time(duration)}

Full transcript with timestamps:
{transcript_text}

Select exactly {CLIPS_COUNT} clips. Each clip should:
- Be 20-90 seconds long (extend the window to capture full context)
- Contain a key insight, funny moment, strong statement, or important point
- Be self-contained (understandable without watching the rest)

Return ONLY valid JSON in this exact format (no extra text, no markdown block fences):
{{
  "clips": [
    {{
      "rank": 1,
      "title": "Short clip title (max 50 chars)",
      "reason": "Why this moment is valuable (1 sentence)",
      "start": "HH:MM:SS",
      "end": "HH:MM:SS"
    }}
  ]
}}"""

    model = genai.GenerativeModel('models/gemini-1.5-flash')
    response = model.generate_content(prompt)
    raw = response.text.strip()
    raw = re.sub(r"```json|```", "", raw).strip()
    data = json.loads(raw)
    return data["clips"]

def cut_clip(video_path: str, start: str, end: str, out_path: str) -> bool:
    cmd = [
        "ffmpeg", "-y",
        "-ss", start,
        "-to", end,
        "-i", video_path,
        "-c:v", "libx264", "-crf", "23", "-preset", "fast",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        out_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0

# ─── Telegram Handlers ───────────────────────────────────────

async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    text = "🎬 *مرحباً بك في بوت تقطيع الفيديوهات بذكاء Gemini الفعلي!*\n\nابعتلي أي رابط يوتيوب وهقوم بتحليله واختيار أقوى اللقطات الحماسية فوراً."
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN)

async def handle_url(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    url = update.message.text.strip()
    if not is_youtube_url(url):
        await update.message.reply_text("❌ الرابط غير صحيح!")
        return

    status_msg = await update.message.reply_text("⏳ جاري تحميل الفيديو من يوتيوب وبدء المعالجة...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            video_path, info = await asyncio.get_event_loop().run_in_executor(None, download_video, url, tmpdir)
            title = info.get("title", "Video")
            duration = info.get("duration", 0)

            if duration > MAX_VIDEO_SECS:
                await status_msg.edit_text("❌ الفيديو أطول من ساعة!")
                return

            await status_msg.edit_text("🎙️ جاري تفريغ الصوت إلى نصوص بـ Whisper...")
            segments = await asyncio.get_event_loop().run_in_executor(None, transcribe_video, video_path)

            await status_msg.edit_text("🧠 ذكاء Gemini يختار الآن أفضل وأقوى المقاطع الفيرال...")
            clips = await asyncio.get_event_loop().run_in_executor(None, pick_best_moments, segments, title, duration)

            await status_msg.edit_text(f"✂️ تم اختيار المقاطع بذكاء! جاري قص وإرسال {len(clips)} كليبات لصفحتك...")

            clips_dir = os.path.join(tmpdir, "clips")
            os.makedirs(clips_dir, exist_ok=True)

            for i, clip in enumerate(clips, 1):
                out_path = os.path.join(clips_dir, f"clip_{i:02d}.mp4")
                success = await asyncio.get_event_loop().run_in_executor(None, cut_clip, video_path, clip["start"], clip["end"], out_path)

                if success and os.path.exists(out_path):
                    caption = f"🎬 *كليب {i}/{len(clips)}*\n📌 _{clip['title']}_\n💡 {clip['reason']}"
                    with open(out_path, "rb") as f:
                        await update.message.reply_video(video=f, caption=caption, parse_mode=ParseMode.MARKDOWN)
            
            await status_msg.edit_text("🎉 تم الانتهاء من إرسال جميع المقاطع الذكية بنجاح!")
        except Exception as e:
            await status_msg.edit_text(f"❌ حدث خطأ أثناء المعالجة بـ Gemini: {str(e)}")

def main():
    app = Application.builder().token(TELEGRAM_TOKEN).read_timeout(60).connect_timeout(60).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_url))
    log.info("Bot is running with Gemini API...")
    app.run_polling(drop_pending_updates=True)

if __name__ == "__main__":
    main()
