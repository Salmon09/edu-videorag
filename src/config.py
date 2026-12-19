"""Central config, read from environment / .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
AUDIO_DIR = DATA_DIR / "audio"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"
for d in (AUDIO_DIR, TRANSCRIPT_DIR):
    d.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))

PINECONE_INDEX = os.getenv("PINECONE_INDEX", "edu-videorag")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")      # tiny/base/small/medium
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")      # cpu / cuda

CHUNK_SEC = float(os.getenv("CHUNK_SEC", "60"))
OVERLAP_SEC = float(os.getenv("OVERLAP_SEC", "10"))
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.35"))         # below this -> refuse

# YouTube search + captions (used by the library builder on your laptop)
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")         # optional; yt-dlp search otherwise
WEB_VIDEOS = int(os.getenv("WEB_VIDEOS", "3"))             # videos read per question
WEB_CHUNK_SEC = float(os.getenv("WEB_CHUNK_SEC", "45"))    # shorter chunks -> tighter clips
MIN_VIDEO_SEC = int(os.getenv("MIN_VIDEO_SEC", "120"))     # skip Shorts
MAX_VIDEO_SEC = int(os.getenv("MAX_VIDEO_SEC", "7200"))    # skip 5-hour streams

# SPPU syllabus library
SYLLABUS_FILE = ROOT / "syllabus" / "sppu_2024_comp.json"
LIBRARY_MANIFEST = DATA_DIR / "library" / "manifest.json"   # which videos were indexed per topic
VIDEOS_PER_TOPIC = int(os.getenv("VIDEOS_PER_TOPIC", "2"))
CAPTION_DELAY_SEC = float(os.getenv("CAPTION_DELAY_SEC", "4"))   # pause between caption downloads
MAX_EMPTY_TOPICS = int(os.getenv("MAX_EMPTY_TOPICS", "3"))       # stop when YouTube starts refusing
WHISPER_FALLBACK = os.getenv("WHISPER_FALLBACK", "0") == "1"       # transcribe audio when captions are refused
WHISPER_MAX_SEC = int(os.getenv("WHISPER_MAX_SEC", "3600"))        # skip longer videos in Whisper mode
WHISPER_BEAM = int(os.getenv("WHISPER_BEAM", "1"))                 # 1 = greedy (fast); 5 = Whisper default (slower)
CAPTION_COOLDOWN_SEC = int(os.getenv("CAPTION_COOLDOWN_SEC", "1800"))  # skip caption routes after a 429
TRUSTED_CHANNELS = [c.strip().lower() for c in os.getenv("TRUSTED_CHANNELS", (
    "NPTEL,NPTEL-NOC IITM,nptelhrd,Neso Academy,Jenny's Lectures CS IT,Abdul Bari,"
    "Education 4u,Sudhakar Atchala,Knowledge Gate,Gate Smashers,5 Minutes Engineering,"
    "CS Talks by Lee,Techdose,Gate Smashers,Ravindrababu Ravula")).split(",") if c.strip()]

# Public demo: visitors can only ask about already-ingested lectures, with a per-session cap,
# so a shared link cannot burn the Gemini / Pinecone quota.
DEMO_MODE = os.getenv("DEMO_MODE", "false").strip().lower() in {"1", "true", "yes"}
DEMO_MAX_QUESTIONS = int(os.getenv("DEMO_MAX_QUESTIONS", "15"))
