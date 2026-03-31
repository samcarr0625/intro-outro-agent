import logging

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
    inference,
    room_io,
)
from livekit.plugins import noise_cancellation, openai, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from openai import OpenAI

from intro_outro_agent import (
    ErrorIntelligence,
    FluentySignals,
    IntroOutroAgent,
    LessonPerformanceMetrics,
    SpeakingMetrics,
)

logger = logging.getLogger("agent")

load_dotenv(".env.local")


def create_mock_intro_lesson_metrics() -> LessonPerformanceMetrics:
    """Create mock metrics for previous lesson (used for intro feedback)."""
    return LessonPerformanceMetrics(
        # Core learning metrics
        score_percentage=78.5,
        time_spent_seconds=1245,
        attempts=5,
        # Error intelligence
        errors=ErrorIntelligence(
            error_type="word_order",
            repeated_errors=["subject-verb agreement", "article usage"],
            total_errors=8,
            unique_errors=6,
        ),
        # Fluency signals
        fluency=FluentySignals(
            speed_vs_accuracy="fast_wrong",  # rushing through material
            hints_used=3,
            confidence_trend="stable",
        ),
        # Speaking metrics (if applicable)
        speaking=SpeakingMetrics(
            pronunciation_success_rate=82.3,
            confidence_rating=3,  # 1-5 scale
            fluency_score=75.0,
        ),
    )


def create_mock_outro_lesson_metrics() -> LessonPerformanceMetrics:
    """Create mock metrics for current lesson (used for outro feedback)."""
    return LessonPerformanceMetrics(
        # Core learning metrics - showing improvement
        score_percentage=85.2,
        time_spent_seconds=1180,
        attempts=4,
        # Error intelligence - fewer errors
        errors=ErrorIntelligence(
            error_type="articles",
            repeated_errors=["article usage"],
            total_errors=5,
            unique_errors=4,
        ),
        # Fluency signals - improved confidence
        fluency=FluentySignals(
            speed_vs_accuracy="slow_careful",  # more deliberate approach
            hints_used=2,
            confidence_trend="improving",
        ),
        # Speaking metrics - better pronunciation
        speaking=SpeakingMetrics(
            pronunciation_success_rate=87.5,
            confidence_rating=4,  # 1-5 scale
            fluency_score=80.0,
        ),
    )


def demo_intro_feedback(llm, language="english"):
    """Generate and display intro feedback based on previous lesson performance."""

    agent = IntroOutroAgent(llm=llm)
    metrics = create_mock_intro_lesson_metrics()

    # Generate intro script
    intro_script = agent.create_intro_script(
        previous_lesson_metrics=metrics,
        learner_name="Ahmad",
        language=language,
    )

    return intro_script


def demo_outro_feedback(llm, language="english"):
    """Generate and display outro feedback based on current lesson performance."""

    agent = IntroOutroAgent(llm=llm)
    metrics = create_mock_outro_lesson_metrics()

    # Generate outro script
    outro_script = agent.create_outro_script(
        current_lesson_metrics=metrics,
        learner_name="Ahmad",
        language=language,
    )

    return outro_script


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""You are a helpful voice AI assistant. The user is interacting with you via voice, even if you perceive the conversation as text.
            You eagerly assist users with their questions by providing information from your extensive knowledge.
            Your responses are concise, to the point, and without any complex formatting or punctuation including emojis, asterisks, or other symbols.
            You are curious, friendly, and have a sense of humor.""",
        )

    # To add tools, use the @function_tool decorator.
    # Here's an example that adds a simple weather tool.
    # You also have to add `from livekit.agents import function_tool, RunContext` to the top of this file
    # @function_tool
    # async def lookup_weather(self, context: RunContext, location: str):
    #     """Use this tool to look up current weather information in the given location.
    #
    #     If the location is not supported by the weather service, the tool will indicate this. You must tell the user the location's weather is unavailable.
    #
    #     Args:
    #         location: The location to look up weather information for (e.g. city name)
    #     """
    #
    #     logger.info(f"Looking up weather for {location}")
    #
    #     return "sunny with a temperature of 70 degrees."


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="my-agent")
async def my_agent(ctx: JobContext):
    # Logging setup
    # Add any other context you want in all log entries here
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Set up a voice AI pipeline using OpenAI, Cartesia, Deepgram, and the LiveKit turn detector
    session = AgentSession(
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all available models at https://docs.livekit.io/agents/models/stt/
        stt=inference.STT(model="deepgram/nova-3", language="multi"),
        # A Large Language Model (LLM) is your agent's brain, processing user input and generating a response
        # See all available models at https://docs.livekit.io/agents/models/llm/
        llm=inference.LLM(model="openai/gpt-4.1-mini"),
        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all available models as well as voice selections at https://docs.livekit.io/agents/models/tts/
        tts=openai.TTS(
            model="gpt-4o-mini-tts",
            voice="cedar",
            instructions="Speak in a friendly and conversational tone.",
            speed=0.9,
        ),
        # VAD and turn detection are used to determine when the user is speaking and when the agent should respond
        # See more at https://docs.livekit.io/agents/build/turns
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        # allow the LLM to generate a response while waiting for the end of turn
        # See more at https://docs.livekit.io/agents/build/audio/#preemptive-generation
        preemptive_generation=True,
    )

    # To use a realtime model instead of a voice pipeline, use the following session setup instead.
    # (Note: This is for the OpenAI Realtime API. For other providers, see https://docs.livekit.io/agents/models/realtime/))
    # 1. Install livekit-agents[openai]
    # 2. Set OPENAI_API_KEY in .env.local
    # 3. Add `from livekit.plugins import openai` to the top of this file
    # 4. Use the following session setup instead of the version above
    # session = AgentSession(
    #     llm=openai.realtime.RealtimeModel(voice="marin")
    # )

    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/models/avatar/
    # avatar = hedra.AvatarSession(
    #   avatar_id="...",  # See https://docs.livekit.io/agents/models/avatar/plugins/hedra
    # )
    # # Start the avatar and wait for it to join
    # await avatar.start(session, room=ctx.room)

    # Start the session, which initializes the voice pipeline and warms up the models
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params: (
                    noise_cancellation.BVCTelephony()
                    if params.participant.kind
                    == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
                    else noise_cancellation.BVC()
                ),
            ),
        ),
    )

    # Create an OpenAI client for feedback generation
    feedback_llm = OpenAI()

    # intro_script = demo_intro_feedback(llm=feedback_llm, language="Pashto")

    # speech_text = intro_script["speech_text"]

    # logger.info("Generated Intro Feedback:")
    # logger.info("Intro Transcript: " + speech_text + "❤️❤️❤️")

    # await session.say(
    #     speech_text,
    #     allow_interruptions=False,
    # )

    outro_script = demo_outro_feedback(llm=feedback_llm, language="Pashto")

    outro_speech_text = outro_script["speech_text"]

    logger.info("Generated Outro Feedback:")
    logger.info("Outro Transcript: " + outro_speech_text + "❤️❤️❤️")

    await session.say(
        outro_speech_text,
        allow_interruptions=False,
    )

    # Join the room and connect to the user
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(server)
