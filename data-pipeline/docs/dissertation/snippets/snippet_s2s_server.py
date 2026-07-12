# CODE SNIPPET — FastAPI Speech-to-Speech Server Endpoints
# Isolated excerpts from sna-s2s/s2s.server/main.py for dissertation inclusion.

# ═══════════════════ Application State & Lifespan ═══════════════════

# Engines are loaded once at startup and stored in shared state so that
# every request reuses the same warm models (ASR, TTS, LLM).

class _AppState:
    asr: Any                   # Wav2Vec2-BERT or Whisper engine
    llm: LLMClient            # Gemini-backed conversational agent
    tts: Any                   # Local F5-TTS engine (Shona voice)
    remote_tts: Any | None     # Optional Modal-hosted TTS endpoint

state = _AppState()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the remote Modal endpoint if configured
    if remote_tts_enabled():
        await asyncio.to_thread(warm_remote_speech_service)

    state.asr = load_asr_engine()
    state.tts = TTSEngine()
    state.remote_tts = load_remote_tts_engine()
    state.llm = LLMClient()

    yield  # Server is running
    print("Shutting down.")

app = FastAPI(title="SNA Speech API", lifespan=lifespan)

# ═══════════════════ ASR Endpoint ═══════════════════

# Accepts raw audio, returns transcribed Shona text.

@app.post("/asr")
async def asr_endpoint(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file.")
    text = await asyncio.to_thread(state.asr.transcribe, audio_bytes)
    return {"text": text}

# ═══════════════════ TTS Endpoint ═══════════════════

# Accepts Shona text and streams back a synthesised WAV file.
# Supports voice selection between local (F5-TTS) and remote (Modal).

@app.post("/tts")
async def tts_endpoint(body: TTSRequest):
    engine = _resolve_tts_engine_for_voice(body.voice)
    wav_bytes = await asyncio.to_thread(engine.synthesize, body.text)
    return StreamingResponse(
        BytesIO(wav_bytes),
        media_type="audio/wav",
        headers={"Content-Disposition": "inline; filename=tts_output.wav"},
    )

# ═══════════════════ S2S Endpoint (Full Pipeline) ═══════════════════

# The core endpoint: ASR → LLM → TTS in a single request.
# Returns JSON with the transcript, LLM reply, and base64-encoded WAV.

@app.post("/s2s")
async def s2s_endpoint(file: UploadFile = File(...), voice: str = LOCAL_TTS_VOICE):
    audio_bytes = await file.read()

    # Stage 1: Transcribe
    transcript = await asyncio.to_thread(state.asr.transcribe, audio_bytes)
    if not transcript:
        raise HTTPException(status_code=422, detail="No speech detected.")

    # Stage 2: Generate conversational reply
    reply = await asyncio.to_thread(state.llm.respond, transcript)

    # Stage 3: Synthesise speech
    engine = _resolve_tts_engine_for_voice(voice)
    wav_bytes = await asyncio.to_thread(engine.synthesize, reply)

    return JSONResponse({
        "wav_base64": b64encode(wav_bytes).decode("ascii"),
        "transcript": transcript,
        "reply": reply,
    })

@app.post("/s2s/reset")
async def s2s_reset_endpoint():
    """Clear the LLM conversation context to start a fresh session."""
    state.llm.reset_context()
    return {"status": "ok"}

# ═══════════════════ LiveKit Token Endpoint ═══════════════════

# Mints a room access token for the browser client and dispatches
# the LiveKit voice agent for real-time conversational sessions.

@app.post("/livekit/token")
async def livekit_token_endpoint(body: LiveKitSessionRequest | None = None):
    session = _create_livekit_session(
        body.room_name if body else None,
        body.voice if body else LOCAL_TTS_VOICE,
    )
    return session.model_dump()

# ═══════════════════ WebSocket Live S2S ═══════════════════

# Real-time speech-to-speech over Gemini Live with local TTS playback.

@app.websocket("/s2s/live")
async def s2s_live_websocket(websocket: WebSocket):
    await run_live_s2s_session(websocket, state.tts)
