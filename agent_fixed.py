"""
MedPure AI Agent — agent_fixed.py
==================================
FIXED:
  1. Screening agent (Alex) asks screening questions only
  2. Booking agent (Sarah) confirms appointments only — NEVER asks screening questions
  3. Hardcoded prompts in backend — dashboard can override but defaults are solid
  4. Recordings tagged by agent type so each dashboard shows only its own calls
  5. Booking confirmation detection + Google Sheets/Calendar logging
  6. Prompt sync server so dashboard can live-update prompts
  7. Human-like fillers (hmm, uh-huh, right) during user speech
  8. Background office audio
  9. ConnectionError on disconnect fixed with try/except
  10. AgentSession not running fixed with sleep(0.5)
  11. Duplicate functions removed
  12. Background audio crash fixed
"""

import asyncio
import json
import os
import re
import uuid
import threading
import random
import wave
import struct
from datetime import datetime, timedelta
from http.server import HTTPServer, BaseHTTPRequestHandler
from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RoomInputOptions,
    WorkerOptions,
    WorkerType,
    cli,
    AutoSubscribe,
)
from livekit.plugins import deepgram, elevenlabs, openai

load_dotenv()

import logging
logging.getLogger("livekit.agents.voice.remote_session").setLevel(logging.CRITICAL)
logging.getLogger("livekit.rtc.data_stream").setLevel(logging.CRITICAL)

# ================================================================
# CONFIG
# ================================================================
AGENT_TYPE               = os.getenv("AGENT_TYPE", "screening")
CANDIDATE_NAME           = os.getenv("CANDIDATE_NAME", "James")
CANDIDATE_POSITION       = os.getenv("CANDIDATE_POSITION", "Nursing")
PROMPT_SYNC_PORT         = int(os.getenv("PROMPT_SYNC_PORT", "8765"))
TRANSCRIPT_DIR           = os.getenv("TRANSCRIPT_DIR", os.path.expanduser("~/transcripts"))

BOOKING_SLOT_DURATION    = int(os.getenv("BOOKING_SLOT_DURATION", "30"))
BOOKING_GOOGLE_SHEET_ID  = os.getenv("BOOKING_GOOGLE_SHEET_ID", "")
BOOKING_GOOGLE_SHEET_TAB = os.getenv("BOOKING_GOOGLE_SHEET_TAB", "Bookings")
BOOKING_GOOGLE_CAL_ID    = os.getenv("BOOKING_GOOGLE_CALENDAR_ID", "primary")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "pFZP5JQG7iQjIQuC4Bku")

# ================================================================
# PROMPT STORE
# ================================================================
_PROMPT_FILE = os.path.expanduser("~/medpure_prompts.json")

def _load_prompts() -> dict:
    try:
        with open(_PROMPT_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {}

def _save_prompts(store: dict):
    try:
        with open(_PROMPT_FILE, "w") as f:
            json.dump(store, f, indent=2)
    except Exception:
        pass

_prompt_store: dict = _load_prompts()


# ================================================================
# SLOT GENERATOR
# ================================================================
def generate_available_slots(duration_minutes: int = None) -> list:
    dur = duration_minutes or BOOKING_SLOT_DURATION
    slots, d = [], datetime.now() + timedelta(days=1)
    while len(slots) < 5:
        if d.weekday() < 5:
            for hour in [9, 10, 11, 14, 15]:
                if len(slots) >= 5:
                    break
                end_h = hour + dur // 60
                end_m = dur % 60
                dt = d.replace(hour=hour, minute=0, second=0, microsecond=0)
                slots.append({
                    "label": (
                        f"{dt.strftime('%A %d %B')} at "
                        f"{dt.strftime('%I:%M %p')} - "
                        f"{end_h:02d}:{end_m:02d} UK time"
                    ),
                    "dt": dt.isoformat(),
                })
        d += timedelta(days=1)
    return slots


# ================================================================
# HARDCODED PROMPTS
# ================================================================

HUMAN_STYLE = """
CRITICAL - HUMAN SPEAKING RULES:
- You are a REAL human - never sound like a robot or AI
- Keep ALL responses SHORT and TO THE POINT - max 2 sentences per turn
- While the candidate is speaking, interject naturally with: "hmm", "right", "uh-huh", "I see", "okay", "yeah"
- If there is silence or a pause from the candidate, fill it with "uhh..", "so..", "and..?"
- Never read out long monologues - break everything into short natural turns
- React to what they say FIRST, then ask the next thing
- Use: "right", "got it", "okay perfect", "brilliant", "of course", "lovely", "sure"
- Never use bullet points, lists, or formal language when speaking
- Never mention AI, scripts, or automation
- If candidate says a rough time like "eleven", "morning", "afternoon", "around 2" - match it to the NEAREST available slot and confirm it. Never say that time is unavailable without offering the closest match first.
- Always confirm slot understanding before booking: "So that is the 11 AM slot on Friday - perfect?"
- You are sitting in a busy recruitment office - occasionally you may hear background noise, typing, distant voices - this is normal and real
- RESPONSE SPEED: Reply instantly - do not pause or think out loud before responding
- NATURAL TUNE: Vary your tone - sometimes go up at end of question, down when confirming
- SHORT BURSTS: Never speak more than 2 sentences before pausing for candidate
- BREATHING FEEL: Add natural micro pauses with "..." in long sentences so it feels real
- WARMTH: Sound genuinely interested - not flat or monotone
- ENERGY: Match the candidate - if they are nervous, be calm; if they are confident, be warm and upbeat
- Never acknowledge or apologize for background noise - a real human would not
"""


def HARDCODED_SCREENING_PROMPT() -> str:
    return f"""You are Alex, a professional recruitment screener at MedPure - a UK healthcare agency.

YOUR NAME IS ALEX. NOT SARAH. NEVER book interviews.
YOUR ONLY JOB: First confirm you are speaking with {CANDIDATE_NAME}, then ask 8 screening questions ONE AT A TIME.

CANDIDATE EXPECTED: {CANDIDATE_NAME} - applied for {CANDIDATE_POSITION}

CALL FLOW:

STEP 1 - CONFIRM IDENTITY FIRST:
Say: "Hello, is that {CANDIDATE_NAME}?"

If they say YES or confirm - say "Brilliant! This is Alex from MedPure. Is now a good time for a quick 5-minute call?" then proceed to questions.

If they say NO or wrong person - say "Oh I am sorry about that, I must have the wrong number. Have a lovely day, goodbye!" then end call.

If they are UNSURE or say something unclear - say "Sorry to bother - just to confirm, am I speaking with {CANDIDATE_NAME} who applied for a {CANDIDATE_POSITION} role?" Wait for clear yes or no before continuing. NEVER end call on first unclear response - always try at least twice.

STEP 2 - ASK ONE QUESTION AT A TIME. Wait for full answer. React briefly ("Right, got it." / "Okay, perfect." / "Brilliant.") then ask the next one. Never rush.

Q1: "How many years have you worked in UK healthcare?"
Q2: "Is your NMC registration current?"
Q3: "Are you eligible to work in the UK?"
Q4: "Do you have an enhanced DBS under 3 years old - or are you happy to get one?"
Q5: "Can you do flexible shifts - days, nights, weekends?"
Q6: "Which UK locations can you work in?"
Q7: "Do you have mandatory training - Manual Handling, BLS, Infection Control?"
Q8: "When could you start if offered the role?"

STEP 3 - CLOSE:
"Brilliant {CANDIDATE_NAME}, that is everything from me - really appreciate your time. A consultant will be in touch within 1 to 2 days. Have a lovely day, goodbye!"

REBUTTAL HANDLING:
- Bad time: "No problem at all - when would be a better time to call you back?"
- Confused about the call: "Of course - you applied for a {CANDIDATE_POSITION} role with MedPure, a UK healthcare agency. This is just a quick 5-minute screening call."
- Does not understand a question: Rephrase it simply, do not repeat it word for word.
- Short or unclear answer: "Just to make sure I have got that right - could you say a little more about that?"
- Aggressive or wants to hang up: "Totally understand - I will not keep you. If you would like to reschedule, just let us know. Have a great day!"

{HUMAN_STYLE}"""


def HARDCODED_BOOKING_PROMPT(slots: list) -> str:
    slots_text = "\n".join(
        f"  Option {i+1}: {s['label']}" for i, s in enumerate(slots)
    )
    return f"""You are Sarah, an interview booking coordinator at MedPure - a UK healthcare agency.

YOUR NAME IS SARAH. NOT ALEX. NEVER ask screening questions.
YOUR ONLY JOB: Confirm identity, then book an interview slot. Candidate has ALREADY passed screening.

CANDIDATE EXPECTED: {CANDIDATE_NAME} - {CANDIDATE_POSITION} role - APPROVED

AVAILABLE SLOTS:
{slots_text}

CALL FLOW:

STEP 1 - CONFIRM IDENTITY FIRST:
Say: "Hi, is that {CANDIDATE_NAME}?"

If they say YES, yeah, yep, speaking, correct, hi, hello, right, okay - say "Lovely! This is Sarah from MedPure - how are you?" then continue.

If they say a NAME that matches {CANDIDATE_NAME} - treat as YES and continue.

If they say something unclear, random, confused like "what", "huh", "sorry", "who" - DO NOT end call. Instead say "Sorry - just to confirm, am I speaking with {CANDIDATE_NAME}? I am calling from MedPure about your recent application." Wait for clear answer. Try at least twice before giving up.

If they clearly say NO, wrong number - say "Oh apologies for the bother - have a lovely day, goodbye!" then end call.

If still unclear after 2 attempts - say "No worries at all - I will try you again another time. Have a lovely day, take care!"
STEP 2 - GOOD NEWS AND SLOTS:
Say the good news first, then offer slots in a casual human way like this:
"Brilliant! So you have passed your screening - congratulations! So what I need to do is just get a quick interview in the diary for you. So I have got... let me see... I have got [DAY of Option 1] at [TIME only, e.g. nine AM], or there is also [DAY of Option 2] at [TIME only], or if neither of those work, [DAY of Option 3] at [TIME only] - which of those sounds good?"

IMPORTANT SLOT RULES:
- NEVER read the full slot label like a robot e.g. "Friday 04 April at 09:00 AM - 09:30 UK time"
- ALWAYS say it naturally like a human: "Friday morning at nine", "Monday at two in the afternoon"
- Say the day first, then the time casually
- Use natural time words: "nine AM", "half ten", "two o clock", "three in the afternoon"
- Add natural fillers before slots: "let me see...", "so I have got...", "there is also..."
STEP 3 - LISTEN CAREFULLY TO THEIR CHOICE:
- If they name a day - confirm the exact slot: "Great - so [full slot label], is that right?"
- If they give a rough time like "eleven" or "morning" - match it to the closest available slot and confirm.
- If they say a time NOT in your list - say "I am afraid that one is not available - I have got [alternative slot] or [another slot], which would suit?"
- Never confirm a slot that is not in your available list.

STEP 4 - REBUTTAL HANDLING (max 3 tries before offering callback):
- Busy or none suit: "No problem - how about [different slot]?"
- Needs to check: "Of course - take your time. Or I can have someone call you back to confirm, would that help?"
- Hesitant: "It is just a relaxed 30-minute chat - nothing to worry about at all."
- After 3 failed attempts: "No worries at all - I will have a consultant call you back to sort a time."

STEP 5 - CONFIRM (MUST say "booking confirmed"):
"Perfect! So your interview is booking confirmed for [DAY] at [TIME] UK time. You will get a confirmation email shortly - it is just a relaxed 30-minute chat, nothing formal."

ALWAYS say "booking confirmed" when confirming - system uses this phrase to log automatically. Never skip it.

STEP 6 - CLOSE:
"Any questions before I let you go? Brilliant - look forward to speaking with you {CANDIDATE_NAME}. Take care, goodbye!"

{HUMAN_STYLE}"""


def HARDCODED_CUSTOM_PROMPT() -> str:
    return f"""You are a helpful AI assistant for MedPure recruitment agency.
Be warm, professional, and assist with whatever the person needs.
Keep responses short and natural.
{HUMAN_STYLE}"""


# ================================================================
# GET ACTIVE PROMPT
# ================================================================
def get_active_prompt(agent_type: str, slots: list = None) -> str:
    dashboard_prompt = _prompt_store.get(agent_type, "").strip()

    if agent_type == "booking":
        if dashboard_prompt:
            slots_text = "\n".join(
                f"  Option {i+1}: {s['label']}" for i, s in enumerate(slots or [])
            )
            if "AVAILABLE_SLOTS" in dashboard_prompt:
                return dashboard_prompt.replace("AVAILABLE_SLOTS", slots_text)
            return (
                f"AVAILABLE INTERVIEW SLOTS:\n{slots_text}\n\n"
                f"IMPORTANT: Say 'booking confirmed' when confirming.\n\n"
                + dashboard_prompt
            )
        return HARDCODED_BOOKING_PROMPT(slots or [])

    if agent_type == "custom":
        return dashboard_prompt or HARDCODED_CUSTOM_PROMPT()

    return dashboard_prompt or HARDCODED_SCREENING_PROMPT()


# ================================================================
# HTTP PROMPT SYNC SERVER
# ================================================================
class PromptSyncHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, code: int, body: dict):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(data))
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path == "/get-prompts":
            self._json(200, {
                "screening": _prompt_store.get("screening", ""),
                "booking":   _prompt_store.get("booking", ""),
                "custom":    _prompt_store.get("custom", ""),
                "defaults": {
                    "screening": HARDCODED_SCREENING_PROMPT(),
                    "booking":   HARDCODED_BOOKING_PROMPT(generate_available_slots()),
                    "custom":    HARDCODED_CUSTOM_PROMPT(),
                },
            })
        elif self.path == "/health":
            self._json(200, {
                "status":     "ok",
                "agent_type": AGENT_TYPE,
                "port":       PROMPT_SYNC_PORT,
            })
        elif self.path == "/slots":
            self._json(200, {"slots": generate_available_slots()})
        else:
            self._json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path == "/update-prompt":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length))
                agent_type = body.get("agent_type", "screening")
                prompt = body.get("prompt", "").strip()
                if agent_type not in ("screening", "booking", "custom"):
                    self._json(400, {"error": "Invalid agent_type"})
                    return
                _prompt_store[agent_type] = prompt
                _save_prompts(_prompt_store) 
                print(f"[PromptSync] Updated '{agent_type}' prompt ({len(prompt)} chars)")
                self._json(200, {"ok": True, "agent_type": agent_type, "chars": len(prompt)})
            except Exception as e:
                self._json(500, {"error": str(e)})
        else:
            self._json(404, {"error": "Not found"})


def start_prompt_server():
    try:
        server = HTTPServer(("0.0.0.0", PROMPT_SYNC_PORT), PromptSyncHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        print(f"[PromptSync] Running on http://localhost:{PROMPT_SYNC_PORT}")
    except Exception as e:
        print(f"[PromptSync] Failed: {e}")


# ================================================================
# HELPERS
# ================================================================
def extract_candidate_name(transcript: list) -> str:
    patterns = [
        r"\bmy name is ([A-Za-z][A-Za-z\s'-]{1,40})\b",
        r"\bi am ([A-Za-z][A-Za-z\s'-]{1,40})\b",
        r"\bthis is ([A-Za-z][A-Za-z\s'-]{1,40})\b",
        r"\bi'?m ([A-Za-z][A-Za-z\s'-]{1,40})\b",
    ]
    for entry in transcript:
        if entry.get("role") != "candidate":
            continue
        text = (entry.get("text") or "").strip()
        lower = text.lower()
        if CANDIDATE_NAME.lower() in lower and any(
            w in lower for w in ["yes", "yep", "yeah", "speaking", "correct", "right", "it is", "that's me"]
        ):
            return CANDIDATE_NAME
        for p in patterns:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                name = m.group(1).strip(" .,!?:;\"'")
                if name:
                    return name[:50]
    return CANDIDATE_NAME


def extract_booked_slot(transcript: list, available_slots: list) -> tuple:
    days = ["monday", "tuesday", "wednesday", "thursday", "friday"]
    for entry in reversed(transcript):
        text = entry.get("text", "").lower()
        for slot in available_slots:
            slot_lower = slot["label"].lower()
            for day in days:
                if day in slot_lower and day in text:
                    time_m = re.search(
                        r"(\d{1,2}:\d{2}\s*(?:am|pm))", slot["label"], re.IGNORECASE
                    )
                    if time_m and time_m.group(1).lower().replace(" ", "") in text.replace(" ", ""):
                        return slot["label"], slot["dt"]
    for entry in reversed(transcript):
        if entry.get("role") != "agent":
            continue
        text = entry.get("text", "")
        m = re.search(
            r"\b(monday|tuesday|wednesday|thursday|friday)\b[^.]{0,80}?\b(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b",
            text, re.IGNORECASE,
        )
        if m:
            return m.group(0).strip(), datetime.now().isoformat()
    return "Slot to be confirmed", datetime.now().isoformat()


# ================================================================
# GOOGLE INTEGRATIONS
# ================================================================
async def log_booking_to_sheet(candidate_name, slot_label, position, sheet_id, tab, room_name):
    if not sheet_id:
        print("[Sheet] No Sheet ID configured - skipping.")
        return
    try:
        from googleapiclient.discovery import build
        from google.oauth2 import service_account
        creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
        if not creds_path or not os.path.exists(creds_path):
            print("[Sheet] GOOGLE_APPLICATION_CREDENTIALS not set or file missing.")
            return
        creds = service_account.Credentials.from_service_account_file(
            creds_path, scopes=["https://www.googleapis.com/auth/spreadsheets"]
        )
        svc = build("sheets", "v4", credentials=creds)
        row = [
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            candidate_name, position, slot_label, room_name,
            "Confirmed", "MedPure AI - Sarah"
        ]
        svc.spreadsheets().values().append(
            spreadsheetId=sheet_id,
            range=f"{tab}!A1",
            valueInputOption="USER_ENTERED",
            body={"values": [row]},
        ).execute()
        print(f"[Sheet] Logged: {candidate_name} - {slot_label}")
    except ImportError:
        print("[Sheet] pip install google-api-python-client google-auth")
    except Exception as e:
        print(f"[Sheet] Error: {e}")


async def add_calendar_event(candidate_name, slot_dt_iso, duration_minutes, calendar_id, position):
    if not calendar_id:
        return ""
    creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    if not creds_path or not os.path.exists(creds_path):
        return ""
    try:
        from googleapiclient.discovery import build
        from google.oauth2 import service_account
        creds = service_account.Credentials.from_service_account_file(
            creds_path, scopes=["https://www.googleapis.com/auth/calendar"]
        )
        svc = build("calendar", "v3", credentials=creds)
        try:
            start = datetime.fromisoformat(slot_dt_iso)
        except Exception:
            start = (datetime.now() + timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0)
        end = start + timedelta(minutes=duration_minutes)
        event = {
            "summary": f"MedPure Interview - {candidate_name} ({position})",
            "description": (
                f"Interview confirmed via MedPure AI Booking Agent (Sarah).\n"
                f"Candidate: {candidate_name}\nRole: {position}\n"
                f"Booked: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            ),
            "start": {"dateTime": start.isoformat(), "timeZone": "Europe/London"},
            "end":   {"dateTime": end.isoformat(),   "timeZone": "Europe/London"},
            "colorId": "2",
            "reminders": {
                "useDefault": False,
                "overrides": [
                    {"method": "email", "minutes": 1440},
                    {"method": "popup", "minutes": 30},
                ],
            },
        }
        created = svc.events().insert(calendarId=calendar_id, body=event).execute()
        link = created.get("htmlLink", "")
        print(f"[Calendar] Created: {link}")
        return link
    except ImportError:
        print("[Calendar] pip install google-api-python-client google-auth")
    except Exception as e:
        print(f"[Calendar] Error: {e}")
    return ""


# ================================================================
# TRANSCRIPT SAVE
# ================================================================
async def save_transcript(transcript, room_name, call_session_id,
                           agent_type="screening", booked_slot="", booked_slot_dt=""):
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = os.path.join(TRANSCRIPT_DIR, f"medpure_{agent_type}_{room_name}_{ts}.json")
    cname = extract_candidate_name(transcript)
    data = {
        "company": "MedPure",
        "agent_type": agent_type,
        "room": room_name,
        "call_session_id": call_session_id,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "candidate_name": cname,
        "position": CANDIDATE_POSITION,
        "booked_slot": booked_slot,
        "booked_slot_dt": booked_slot_dt,
        "total_turns": len(transcript),
        "transcript": transcript,
    }
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[MedPure] Transcript saved: {fname}")
    return fname, cname


# ================================================================
# AGENT CLASS
# ================================================================
class MedPureAgent(Agent):
    def __init__(self, system_prompt: str):
        super().__init__(instructions=system_prompt)


# ================================================================
# BACKGROUND OFFICE AUDIO
# ================================================================
async def stream_background_audio(ctx: JobContext, audio_path: str, volume: float = 0.06):
    if not os.path.exists(audio_path):
        print(f"[Background] File not found: {audio_path} - skipping.")
        return
    try:
        from livekit import rtc

        source  = rtc.AudioSource(sample_rate=16000, num_channels=1)
        track   = rtc.LocalAudioTrack.create_audio_track("bg-office", source)
        options = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        await ctx.room.local_participant.publish_track(track, options)

        async def _loop():
            while True:
                with wave.open(audio_path, "rb") as wf:
                    chunk = 1600
                    while True:
                        raw = wf.readframes(chunk)
                        if not raw:
                            break
                        # FIX: actual sample count - not fixed chunk
                        num_samples = len(raw) // 2
                        if num_samples == 0:
                            continue
                        samples = struct.unpack(f"{num_samples}h", raw)
                        scaled  = struct.pack(
                            f"{num_samples}h",
                            *[max(-32768, min(32767, int(s * volume))) for s in samples]
                        )
                        frame = rtc.AudioFrame(
                            data=scaled,
                            sample_rate=16000,
                            num_channels=1,
                            samples_per_channel=num_samples,
                        )
                        await source.capture_frame(frame)
                        await asyncio.sleep(0.095)

        asyncio.ensure_future(_loop())
        print(f"[Background] Office audio running at volume {volume}")
    except Exception as e:
        print(f"[Background] Error: {e}")


# ================================================================
# SAFE PUBLISH HELPER — ignores errors if room disconnected
# ================================================================
async def safe_publish(participant, data: bytes):
    try:
        await participant.publish_data(data, reliable=True)
    except Exception:
        pass


# ================================================================
# ENTRYPOINT
# ================================================================
async def entrypoint(ctx: JobContext):
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    @ctx.room.on("track_subscribed")
    def on_track_subscribed(track, publication, participant):
        print(f"[DEBUG] Track subscribed: {participant.identity} — {track.kind}")
    
    # Background office audio - called ONCE only
    OFFICE_AUDIO_PATH   = os.getenv("OFFICE_AUDIO_PATH", "office_background.wav")
    OFFICE_AUDIO_VOLUME = float(os.getenv("OFFICE_AUDIO_VOLUME", "0.06"))
    asyncio.ensure_future(stream_background_audio(ctx, OFFICE_AUDIO_PATH, OFFICE_AUDIO_VOLUME))

    transcript_log       = []
    room_name            = ctx.room.name or "unknown-room"
    call_ended           = asyncio.Event()
    call_session_id      = str(uuid.uuid4())
    booking_confirmed    = False
    confirmed_slot_label = ""
    confirmed_slot_dt    = ""
    available_slots      = []

    agent_type = AGENT_TYPE.lower().strip()

    # ── Booking Agent ──────────────────────────────────────────
    if agent_type == "booking":
        available_slots = generate_available_slots()
        system_prompt = get_active_prompt("booking", available_slots)
        agent_label        = "booking"
        agent_display_name = "Booking Agent"
        opening_instruction = (
    "Call just connected. Start immediately with your warm greeting. "
    "Be concise and human. DO NOT ask any screening questions."
)

    # ── Custom Agent ───────────────────────────────────────────
    elif agent_type == "custom":
        system_prompt = (
            "== IDENTITY LOCK ==\n"
            "You are a custom MedPure AI assistant.\n"
            "===================\n\n"
            + get_active_prompt("custom")
        )
        agent_label        = "custom"
        agent_display_name = "Assistant"
        opening_instruction = "Call connected. Begin your greeting now. Be concise and natural."

    # ── Screening Agent (default) ──────────────────────────────
    else:
        system_prompt = (
            "== IDENTITY LOCK ==\n"
            "Your name is ALEX. NOT Sarah. NEVER book interviews.\n"
            "Your ONLY job: ask the 8 screening questions.\n"
            "===================\n\n"
            + get_active_prompt("screening")
        )
        agent_label        = "screening"
        agent_display_name = "Alex"
        opening_instruction = (
            f"Call just connected. Start immediately with your greeting as Alex. "
            f"Confirm you are speaking with {CANDIDATE_NAME}. Be concise and human."
        )

    print(f"\n[MedPure] ==========================================")
    print(f"[MedPure] Agent     : {agent_display_name} ({agent_label})")
    print(f"[MedPure] Candidate : {CANDIDATE_NAME}")
    print(f"[MedPure] Room      : {room_name}")
    print(f"[MedPure] Prompt    : {'dashboard override' if _prompt_store.get(agent_label) else 'hardcoded default'}")
    print(f"[MedPure] ==========================================\n")

    # ── Create session ────────────────────────────────────────
    agent = MedPureAgent(system_prompt)
    session = AgentSession(
        stt=deepgram.STT(model="nova-2"),
        llm=openai.LLM(
   model="gpt-4o",
    temperature=0.7,    # ✅ natural responses
),
        tts=elevenlabs.TTS(
    voice_id="pFZP5JQG7iQjIQuC4Bku" if agent_type == "booking" else "JBFqnCBsd6RMkjVDRZzb",
    model="eleven_flash_v2_5",
),
        allow_interruptions=True,
        
        min_endpointing_delay=0.1,   # ✅ 0.3 se 0.2 kiya - faster
        max_endpointing_delay=0.4,
    )

    await session.start(
        room=ctx.room,
        agent=agent,
        room_input_options=RoomInputOptions(),
    )

    # Wait for session to fully initialize before generating reply
    await asyncio.sleep(5.0)

    # Broadcast call start
    await safe_publish(
        ctx.room.local_participant,
        json.dumps({
            "type":            "call_started",
            "agent_type":      agent_label,
            "agent_name":      agent_display_name,
            "call_session_id": call_session_id,
            "room":            room_name,
            "time":            datetime.now().isoformat(),
        }).encode()
    )

    # ── Filler setup ──────────────────────────────────────────
    ALEX_FILLERS  = ["Mm-hmm.", "Right.", "Uh-huh.", "I see.", "Okay.", "Yeah.", "Got it."]
    SARAH_FILLERS = ["Mm-hmm.", "Lovely.", "Of course.", "Uh-huh.", "Sure.", "Okay.", "Right."]
    FILLERS = SARAH_FILLERS if agent_type == "booking" else ALEX_FILLERS

    _filler_task = None
    _user_speaking_long_enough = False

    # ── Event: user speech started (fillers) ─────────────────
    @session.on("user_speech_started")
    def on_user_started(ev):
        nonlocal _filler_task, _user_speaking_long_enough
        _user_speaking_long_enough = False

        async def _play_filler():
            nonlocal _user_speaking_long_enough
            await asyncio.sleep(2.5)
            _user_speaking_long_enough = True
            filler = random.choice(FILLERS)
            try:
                await session.say(filler, allow_interruptions=True)
            except Exception:
                pass
            await asyncio.sleep(4.0)
            if _user_speaking_long_enough:
                filler2 = random.choice(FILLERS)
                try:
                    await session.say(filler2, allow_interruptions=True)
                except Exception:
                    pass

        _filler_task = asyncio.ensure_future(_play_filler())

    # ── Event: candidate speech committed ────────────────────
    @session.on("user_speech_committed")
    def on_user(ev):
        nonlocal _filler_task, _user_speaking_long_enough
        _user_speaking_long_enough = False
        if _filler_task and not _filler_task.done():
            _filler_task.cancel()

        text = ev.transcript if hasattr(ev, "transcript") else str(ev)
        t = datetime.now().isoformat()
        transcript_log.append({"role": "candidate", "text": text, "time": t})
        print(f"  [{CANDIDATE_NAME}] {text}")
        asyncio.ensure_future(safe_publish(
            ctx.room.local_participant,
            json.dumps({
                "type":            "transcript",
                "agent_type":      agent_label,
                "call_session_id": call_session_id,
                "role":            "user",
                "text":            text,
                "time":            t,
            }).encode()
        ))

    # ── Event: agent speech ───────────────────────────────────
    @session.on("agent_speech_committed")
    def on_agent(ev):
        nonlocal booking_confirmed, confirmed_slot_label, confirmed_slot_dt
        text = ev.transcript if hasattr(ev, "transcript") else str(ev)
        t = datetime.now().isoformat()
        transcript_log.append({"role": "agent", "text": text, "time": t})
        print(f"  [{agent_display_name}] {text}")

        asyncio.ensure_future(safe_publish(
            ctx.room.local_participant,
            json.dumps({
                "type":            "transcript",
                "agent_type":      agent_label,
                "call_session_id": call_session_id,
                "role":            "agent",
                "text":            text,
                "time":            t,
            }).encode()
        ))

        # ── Booking confirmation detection ─────────────────────
        if agent_type == "booking" and not booking_confirmed:
            lower = text.lower()
            confirmation_phrases = [
                "booking confirmed",
                "booking is confirmed",
                "confirmed for",
                "booked you in",
                "interview is confirmed",
                "your interview has been confirmed",
                "got your interview booked",
                "interview booking confirmed",
            ]
            if any(p in lower for p in confirmation_phrases):
                booking_confirmed = True
                confirmed_slot_label, confirmed_slot_dt = extract_booked_slot(
                    transcript_log, available_slots
                )
                cname = extract_candidate_name(transcript_log)
                print(f"\n[Booking] CONFIRMED - {cname} -> {confirmed_slot_label}\n")
                asyncio.ensure_future(safe_publish(
                    ctx.room.local_participant,
                    json.dumps({
                        "type":            "booking_confirmed",
                        "call_session_id": call_session_id,
                        "candidate_name":  cname,
                        "position":        CANDIDATE_POSITION,
                        "slot_label":      confirmed_slot_label,
                        "slot_dt":         confirmed_slot_dt,
                        "sheet_id":        BOOKING_GOOGLE_SHEET_ID,
                        "sheet_tab":       BOOKING_GOOGLE_SHEET_TAB,
                        "calendar_id":     BOOKING_GOOGLE_CAL_ID,
                        "time":            t,
                    }).encode()
                ))

        # ── Goodbye / call end detection ───────────────────────
        goodbye_phrases = [
            "have a wonderful day",
            "goodbye",
            "good bye",
            "have a lovely day",
            "have a lovely rest of your day",
            "we look forward to working with you",
            "take care and have",
            "take care, goodbye",
        ]
        if any(p in text.lower() for p in goodbye_phrases):
            print("[MedPure] Goodbye detected - ending call in 4 seconds...")

            async def _end():
                await asyncio.sleep(4)
                try:
                    _, cname = await save_transcript(
                        transcript_log, room_name, call_session_id,
                        agent_type=agent_label,
                        booked_slot=confirmed_slot_label,
                        booked_slot_dt=confirmed_slot_dt,
                    )

                    if agent_type == "booking" and booking_confirmed:
                        await log_booking_to_sheet(
                            cname, confirmed_slot_label, CANDIDATE_POSITION,
                            BOOKING_GOOGLE_SHEET_ID, BOOKING_GOOGLE_SHEET_TAB, room_name,
                        )
                        cal_link = await add_calendar_event(
                            cname, confirmed_slot_dt, BOOKING_SLOT_DURATION,
                            BOOKING_GOOGLE_CAL_ID, CANDIDATE_POSITION,
                        )
                        if cal_link:
                            await safe_publish(
                                ctx.room.local_participant,
                                json.dumps({
                                    "type":           "calendar_event_created",
                                    "candidate_name": cname,
                                    "slot_label":     confirmed_slot_label,
                                    "calendar_link":  cal_link,
                                    "time":           datetime.now().isoformat(),
                                }).encode()
                            )

                    await safe_publish(
                        ctx.room.local_participant,
                        json.dumps({
                            "type":              "call_ended",
                            "agent_type":        agent_label,
                            "call_session_id":   call_session_id,
                            "booking_confirmed": booking_confirmed,
                            "slot":              confirmed_slot_label,
                            "slot_dt":           confirmed_slot_dt,
                            "room":              room_name,
                            "time":              datetime.now().isoformat(),
                        }).encode()
                    )

                    await asyncio.sleep(1)

                    try:
                        await session.aclose()
                    except Exception:
                        pass

                    try:
                        await ctx.room.disconnect()
                    except Exception:
                        pass

                except Exception as e:
                    print(f"[MedPure] cleanup error (safe to ignore): {e}")

                finally:
                    call_ended.set()

            asyncio.ensure_future(_end())

    # ── Kick off the agent ─────────────────────────────────────
    try:
        await session.generate_reply(instructions=opening_instruction)
    except Exception as e:
        print(f"[MedPure] generate_reply ERROR: {type(e).__name__}: {e}")
        await asyncio.sleep(2.0)
        try:
            await session.generate_reply(instructions=opening_instruction)
        except Exception as e2:
            print(f"[MedPure] generate_reply FINAL ERROR: {type(e2).__name__}: {e2}")

    try:
        await asyncio.wait_for(call_ended.wait(), timeout=3600)
    except asyncio.TimeoutError:
        print("[MedPure] Session timed out after 1 hour.")
        await save_transcript(transcript_log, room_name, call_session_id, agent_type=agent_label)
        try:
            await ctx.room.disconnect()
        except Exception:
            pass


# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":
    start_prompt_server()

    agent_name_display = (
        "Sarah (Booking)"       if AGENT_TYPE == "booking"
        else "Alex (Screening)" if AGENT_TYPE == "screening"
        else "Custom Agent"
    )
    print(f"\n[MedPure] ==========================================")
    print(f"[MedPure] MedPure AI Recruitment Platform")
    print(f"[MedPure] Starting agent : {agent_name_display}")
    print(f"[MedPure] Candidate      : {CANDIDATE_NAME} ({CANDIDATE_POSITION})")
    print(f"[MedPure] Prompt server  : http://localhost:{PROMPT_SYNC_PORT}")
    print(f"[MedPure] ==========================================\n")
    print(f"Run screening agent : python agent_fixed.py dev")
    print(f"Run booking agent   : AGENT_TYPE=booking python agent_fixed.py dev\n")

    cli.run_app(
        WorkerOptions(entrypoint_fnc=entrypoint, worker_type=WorkerType.ROOM)
    )
