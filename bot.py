import asyncio
import logging
import os
import shutil
import uuid
from pathlib import Path
from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from director import (
    build_caption_files,
    direct_scenes,
    extract_word_timestamps,
    segment_by_vocal_rhythm,
)
from renderer import (
    finalize_youtube_video,
    get_stream_duration,
    render_scene_clip,
    stitch_clips_chunked,
)

load_dotenv()

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("video-bot")

JOBS_ROOT = os.getenv("JOBS_DIR", "/app/jobs")
os.makedirs(JOBS_ROOT, exist_ok=True)


def get_user_workspace(user_id: int) -> Path:
    ws = Path(JOBS_ROOT) / f"user_{user_id}"
    (ws / "assets").mkdir(parents=True, exist_ok=True)
    return ws


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = (
        "<b>Faceless YouTube Video Engine</b>\n\n"
        "1. Send your voiceover audio file (MP3, WAV, M4A, or voice note).\n"
        "2. Send your images and/or video clips.\n"
        "3. Run <code>/render your directing prompt</code> for 1080p or <code>/render4k your directing prompt</code> for 4K.\n\n"
        "Use <code>/clear</code> to reset uploaded files."
    )
    await update.message.reply_text(msg, parse_mode=ParseMode.HTML)


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    ws = get_user_workspace(update.effective_user.id)
    if ws.exists():
        shutil.rmtree(ws, ignore_errors=True)
    get_user_workspace(update.effective_user.id)
    await update.message.reply_text("Workspace cleared.", parse_mode=ParseMode.HTML)


async def handle_media(update: Update, context: ContextTypes.DEFAULT_TYPE):
    ws = get_user_workspace(update.effective_user.id)
    msg = update.message

    if msg.voice or msg.audio:
        tg_file = await (msg.voice or msg.audio).get_file()
        ext = ".ogg" if msg.voice else (Path(msg.audio.file_name or "voice.mp3").suffix or ".mp3")
        dest = ws / f"voiceover{ext}"
        await tg_file.download_to_drive(custom_path=str(dest))
        await msg.reply_text(f"Voiceover saved: <code>{dest.name}</code>", parse_mode=ParseMode.HTML)
        return

    if msg.photo:
        tg_file = await msg.photo[-1].get_file()
        idx = len(list((ws / "assets").iterdir())) + 1
        dest = ws / "assets" / f"asset_{idx:03d}.jpg"
        await tg_file.download_to_drive(custom_path=str(dest))
        await msg.reply_text(f"Image queued ({idx} total): <code>{dest.name}</code>", parse_mode=ParseMode.HTML)
        return

    if msg.video:
        tg_file = await msg.video.get_file()
        idx = len(list((ws / "assets").iterdir())) + 1
        dest = ws / "assets" / f"asset_{idx:03d}.mp4"
        await tg_file.download_to_drive(custom_path=str(dest))
        await msg.reply_text(f"Clip queued ({idx} total): <code>{dest.name}</code>", parse_mode=ParseMode.HTML)
        return

    if msg.document:
        fname = msg.document.file_name or "file.bin"
        ext = Path(fname).suffix.lower()
        tg_file = await msg.document.get_file()
        if ext in {".mp3", ".wav", ".m4a", ".ogg", ".aac", ".flac"}:
            dest = ws / f"voiceover{ext}"
            await tg_file.download_to_drive(custom_path=str(dest))
            await msg.reply_text(f"Voiceover saved: <code>{dest.name}</code>", parse_mode=ParseMode.HTML)
        elif ext in {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".mkv"}:
            idx = len(list((ws / "assets").iterdir())) + 1
            dest = ws / "assets" / f"asset_{idx:03d}{ext}"
            await tg_file.download_to_drive(custom_path=str(dest))
            await msg.reply_text(f"Asset queued ({idx} total): <code>{dest.name}</code>", parse_mode=ParseMode.HTML)


def run_render_pipeline(
    ws: Path,
    user_prompt: str,
    width: int,
    height: int,
) -> tuple[str, str, int, float]:
    audio_candidates = sorted(ws.glob("voiceover.*"))
    if not audio_candidates:
        raise FileNotFoundError("No voiceover audio found. Upload an audio file first.")

    audio_path = str(audio_candidates[0])
    assets = sorted((ws / "assets").iterdir())
    if not assets:
        raise FileNotFoundError("No images or video clips found. Upload at least one visual asset.")

    job_dir = ws / f"build_{uuid.uuid4().hex[:8]}"
    job_dir.mkdir(parents=True, exist_ok=True)

    words = extract_word_timestamps(audio_path, str(job_dir))
    if not words:
        raise RuntimeError("No speech detected in the uploaded voiceover.")

    phrases = segment_by_vocal_rhythm(words)
    asset_map = {a.name: str(a) for a in assets}
    scenes = direct_scenes(phrases, user_prompt, list(asset_map.keys()))

    ass_path = str(job_dir / "captions.ass")
    srt_path = str(job_dir / "captions.srt")
    build_caption_files(words, ass_path, srt_path, width=width, height=height, max_words=4)

    rendered_clips = []
    for scene in scenes:
        clip_out = str(job_dir / f"scene_{scene['phrase_index']:04d}.mp4")
        render_scene_clip(
            scene=scene,
            asset_path=asset_map[scene["asset_file"]],
            out_clip=clip_out,
            width=width,
            height=height,
            fps=30,
        )
        rendered_clips.append(clip_out)

    silent_video = stitch_clips_chunked(
        clips=rendered_clips,
        work_dir=str(job_dir),
        trans_dur=0.4,
        batch_size=12,
        width=width,
        height=height,
        fps=30,
    )

    audio_dur = get_stream_duration(audio_path, "a:0")
    burn_subs = audio_dur <= 900.0  # Burn captions under 15 mins; use SRT stream copy above 15 mins
    final_mp4 = str(job_dir / f"youtube_{width}x{height}.mp4")

    finalize_youtube_video(
        silent_video=silent_video,
        audio_path=audio_path,
        ass_path=ass_path,
        output_path=final_mp4,
        burn_subtitles=burn_subs,
    )

    return final_mp4, srt_path, len(scenes), audio_dur


async def _execute_render(update: Update, context: ContextTypes.DEFAULT_TYPE, width: int, height: int):
    ws = get_user_workspace(update.effective_user.id)
    user_prompt = " ".join(context.args).strip() or "Dark atmospheric storytelling, smooth motion, rhythmic cuts"

    status_msg = await update.message.reply_text(
        f"<b>Rendering started</b> ({width}x{height})\nAnalyzing voiceover rhythm and building scenes...",
        parse_mode=ParseMode.HTML,
    )

    try:
        final_mp4, srt_path, scene_count, duration = await asyncio.to_thread(
            run_render_pipeline, ws, user_prompt, width, height
        )

        await status_msg.edit_text(
            f"<b>Render complete</b>\nScenes: <code>{scene_count}</code> | Duration: <code>{duration:.1f}s</code>\nUploading files...",
            parse_mode=ParseMode.HTML,
        )

        file_size = os.path.getsize(final_mp4)
        if file_size <= 49 * 1024 * 1024:
            with open(final_mp4, "rb") as vf:
                await update.message.reply_video(
                    video=vf,
                    caption=f"YouTube Master ({width}x{height}) | {scene_count} rhythm-synced scenes",
                    supports_streaming=True,
                )
        else:
            await update.message.reply_text(
                f"File exceeds Telegram's 50MB bot upload limit ({file_size / (1024*1024):.1f} MB).\n"
                f"Saved on EC2 at: <code>{final_mp4}</code>",
                parse_mode=ParseMode.HTML,
            )

        with open(srt_path, "rb") as sf:
            await update.message.reply_document(document=sf, filename="youtube_captions.srt")

    except Exception as exc:
        logger.exception("Render pipeline failed")
        await status_msg.edit_text(
            f"<b>Render failed:</b> <code>{exc}</code>",
            parse_mode=ParseMode.HTML,
        )


async def cmd_render(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _execute_render(update, context, 1920, 1080)


async def cmd_render4k(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _execute_render(update, context, 3840, 2160)


def main():
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    app = ApplicationBuilder().token(token).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("clear", cmd_clear))
    app.add_handler(CommandHandler("render", cmd_render))
    app.add_handler(CommandHandler("render4k", cmd_render4k))
    app.add_handler(
        MessageHandler(
            filters.VOICE | filters.AUDIO | filters.PHOTO | filters.VIDEO | filters.Document.ALL,
            handle_media,
        )
    )

    logger.info("Bot polling started")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
