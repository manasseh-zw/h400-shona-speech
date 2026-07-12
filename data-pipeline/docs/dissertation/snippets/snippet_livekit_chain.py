# CODE SNIPPET — LiveKit Chained Voice Agent
# Isolated excerpts from sna-s2s/s2s.server/livekit_chain.py for dissertation inclusion.

# ═══════════════════ LocalASRSTT Adapter ═══════════════════

# Wraps the offline Wav2Vec2-BERT ASR engine as a LiveKit STT plugin.
# VAD-segmented audio frames are combined, converted to WAV, and transcribed
# in a thread pool to avoid blocking the agent's async event loop.

class ASRSTT(stt.STT):
    def __init__(self, engine, on_user_turn_final=None):
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=False, interim_results=False,
            )
        )
        self._engine = engine
        self._language = os.getenv("LIVEKIT_STT_LANGUAGE", "sn")
        self._on_user_turn_final = on_user_turn_final

    async def _recognize_impl(self, buffer, *, language=None, conn_options):
        frame = combine_frames(buffer)
        wav_bytes = frame.to_wav_bytes()
        text = await asyncio.to_thread(self._engine.transcribe, wav_bytes)
        cleaned = text.strip()

        alternatives = (
            [SpeechData(language=self._language, text=cleaned, confidence=1.0)]
            if cleaned else []
        )

        # Publish user turn event over the data channel for UI feedback
        if cleaned and self._on_user_turn_final is not None:
            await self._on_user_turn_final({
                "type": "user_turn_final",
                "text": cleaned,
                "timestamp": _timestamp_ms(),
            })

        return SpeechEvent(
            type=SpeechEventType.FINAL_TRANSCRIPT,
            request_id=uuid.uuid4().hex,
            alternatives=alternatives,
        )

# ═══════════════════ Agent Session & Turn Handling ═══════════════════

# The entrypoint wires all adapters together and configures the turn-taking
# policy: dynamic endpointing (variable silence threshold), adaptive
# interruption support, and disabled preemptive generation.

async def entrypoint(ctx: JobContext):
    await ctx.connect(auto_subscribe=AutoSubscribe.SUBSCRIBE_ALL)
    selected_voice = _selected_voice(ctx.room)

    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        turn_handling={
            "endpointing": {
                "mode": "dynamic",
                "min_delay": float(os.getenv("LIVEKIT_MIN_ENDPOINTING_DELAY", "0.5")),
                "max_delay": float(os.getenv("LIVEKIT_MAX_ENDPOINTING_DELAY", "1.8")),
            },
            "interruption": {
                "enabled": True,
                "mode": "adaptive",
                "min_duration": float(os.getenv("LIVEKIT_INTERRUPT_MIN_DURATION", "0.4")),
                "resume_false_interruption": True,
            },
            "preemptive_generation": {"enabled": False},
        },
    )

    publish_room_event = _create_room_event_publisher(ctx.room.local_participant)

    agent = Agent(
        instructions=SYSTEM_PROMPT,
        stt=LocalASRSTT(ctx.proc.userdata["asr_engine"],
                        on_user_turn_final=publish_room_event),
        llm=GeminiTextLLM(on_assistant_turn_started=publish_room_event,
                          on_assistant_turn_final=publish_room_event),
        tts=VoiceSelectableTTS(
            _tts_engine_for_voice(ctx.proc, selected_voice),
            selected_voice,
        ),
    )

    await session.start(agent=agent, room=ctx.room)
