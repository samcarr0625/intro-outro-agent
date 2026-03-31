"""
Intro/Outro Agent for Dax
==============================================================================
Generates personalized, time-limited feedback at the start of a lesson (Intro)
and end of a lesson (Outro). Delivers 1-way spoken feedback in learner's language.

CEO Vision:
- 1 strength + 1 weakness + 1 clear next step
- Track only essential learning metrics (not noisy data)
- Max 25 seconds of audio
- Non-interactive, one-way delivery
- Makes learner feel understood, encouraged, and guided
"""

import json
from datetime import datetime
from typing import Any, Optional, TypedDict

# ============================================================================
# DATA STRUCTURES
# ============================================================================


class ErrorIntelligence(TypedDict, total=False):
    """Error analysis from lesson"""

    error_type: str  # "vocab", "grammar", "word_order", "pronunciation", "other"
    repeated_errors: list[str]  # errors made more than once
    total_errors: int
    unique_errors: int


class FluentySignals(TypedDict, total=False):
    """Fluency indicators during lesson"""

    speed_vs_accuracy: (
        str  # "fast_right", "fast_wrong", "slow_careful", "slow_confused"
    )
    hints_used: int
    confidence_trend: str  # "improving", "stable", "declining"


class SpeakingMetrics(TypedDict, total=False):
    """Speaking assessment (if applicable to lesson)"""

    pronunciation_success_rate: float  # 0-100
    confidence_rating: int  # 1-5
    fluency_score: float  # 0-100


class LessonPerformanceMetrics(TypedDict, total=False):
    """
    ESL-smart performance tracking (minimal, focused data)
    Only captures what helps learner feel understood and guided
    """

    # Core learning
    score_percentage: float  # 0-100
    time_spent_seconds: int
    attempts: int

    # Error intelligence
    errors: ErrorIntelligence

    # Fluency signals
    fluency: FluentySignals

    # Speaking (if applicable)
    speaking: Optional[SpeakingMetrics]


class FeedbackContent(TypedDict, total=False):
    """Generated feedback structure"""

    strength: str  # What learner did well
    weakness: str  # Area needing improvement
    next_step: str  # Clear actionable guidance
    language: str  # Language of feedback
    estimated_duration_seconds: int
    confidence_score: float


# ============================================================================
# INTRO/OUTRO AGENT CLASS
# ============================================================================


class IntroOutroAgent:
    """
    Generates personalized feedback for lesson intro/outro using LLM.
    Delivers encouragement and guidance in learner's native language.
    Uses structured output with strength, weakness, and next_step.
    """

    def __init__(self, llm):
        """
        Initialize the Intro/Outro Agent with an OpenAI client.

        Args:
            llm: An OpenAI client instance for making API calls
        """
        self.max_feedback_duration_seconds = 25
        self.min_feedback_duration_seconds = 15
        self.llm = llm

    def _build_metrics_context(self, metrics: LessonPerformanceMetrics) -> str:
        """Build context string from metrics."""
        context_parts = [f"Score: {metrics.get('score_percentage', 0)}%"]
        context_parts.append(
            f"Time spent: {metrics.get('time_spent_seconds', 0)} seconds"
        )
        context_parts.append(f"Attempts: {metrics.get('attempts', 0)}")

        if metrics.get("errors"):
            errors = metrics["errors"]
            context_parts.append(
                f"Error type: {errors.get('error_type', 'N/A')}, "
                f"Repeated errors: {errors.get('repeated_errors', [])}, "
                f"Total errors: {errors.get('total_errors', 0)}"
            )

        if metrics.get("fluency"):
            fluency = metrics["fluency"]
            context_parts.append(
                f"Speed vs accuracy: {fluency.get('speed_vs_accuracy', 'N/A')}, "
                f"Confidence trend: {fluency.get('confidence_trend', 'N/A')}, "
                f"Hints used: {fluency.get('hints_used', 0)}"
            )

        if metrics.get("speaking"):
            speaking = metrics["speaking"]
            context_parts.append(
                f"Pronunciation success rate: {speaking.get('pronunciation_success_rate', 0)}%, "
                f"Confidence rating: {speaking.get('confidence_rating', 0)}/5, "
                f"Fluency score: {speaking.get('fluency_score', 0)}"
            )

        return "\n- ".join(context_parts)

    def _generate_intro_prompt(
        self, metrics: LessonPerformanceMetrics, learner_name: str, language: str
    ) -> str:
        """Generate prompt specifically for lesson introduction."""
        context = self._build_metrics_context(metrics)
        return f"""You are a friendly ESL teacher talking to {learner_name} before their lesson today.

Look at what they did in their last lesson:
- {context}

Give them simple, easy feedback in {language} language:
1. One thing they did well
2. One thing to practice today
3. What to focus on now

Use very simple words. Be friendly and encouraging. Respond with ONLY this JSON (no extra text):
{{
    "strength": "One simple thing they did well (very short, under 15 words)",
    "weakness": "One simple thing to practice (very short, under 15 words)",
    "next_step": "One simple thing to focus on today (very short, under 15 words)"
}}"""

    def _generate_outro_prompt(
        self, metrics: LessonPerformanceMetrics, learner_name: str, language: str
    ) -> str:
        """Generate prompt specifically for lesson analytics."""
        context = self._build_metrics_context(metrics)
        return f"""You are a friendly ESL teacher talking to {learner_name} after their lesson.

Look at what they did today:
- {context}

Give them simple, easy feedback in {language} language:
1. One thing they did well today
2. One thing to get better at
3. What to practice next

Use very simple words. Be friendly and encouraging. Respond with ONLY this JSON (no extra text):
{{
    "strength": "One simple thing they did well today (very short, under 15 words)",
    "weakness": "One simple thing to get better at (very short, under 15 words)",
    "next_step": "One simple thing to practice next (very short, under 15 words)"
}}"""

    def generate_feedback_with_llm(
        self,
        metrics: LessonPerformanceMetrics,
        feedback_type: str,
        learner_name: str,
        language: str = "english",
    ) -> dict[str, str]:
        """
        Generate structured feedback using LLM.

        Args:
            metrics: Lesson performance metrics
            feedback_type: "intro" or "outro"
            learner_name: Name of learner
            language: Language code (english, dari, pashto)

        Returns:
            Dict with keys: strength, weakness, next_step
        """
        # Select appropriate prompt based on feedback type
        if feedback_type.lower() == "intro":
            prompt = self._generate_intro_prompt(metrics, learner_name, language)
        else:  # outro
            prompt = self._generate_outro_prompt(metrics, learner_name, language)

        # Use OpenAI client to call the API with a single response
        response = self.llm.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=0.7,
            max_tokens=200,
        )

        response_text = response.choices[0].message.content

        # Parse the response
        # Try to extract JSON from the response
        try:
            # Clean up the response - remove markdown code blocks if present
            cleaned = response_text.strip()
            if cleaned.startswith("```"):
                # Remove markdown code block
                start = cleaned.find("{")
                end = cleaned.rfind("}") + 1
                cleaned = cleaned[start:end]

            feedback = json.loads(cleaned)
            return {
                "strength": feedback.get("strength", "You did well."),
                "weakness": feedback.get("weakness", "Keep practicing."),
                "next_step": feedback.get("next_step", "Continue with your lessons."),
            }
        except json.JSONDecodeError:
            # Fallback if LLM response can't be parsed
            return {
                "strength": "You showed effort and engagement.",
                "weakness": "There are still areas to improve.",
                "next_step": "Keep practicing regularly to enhance your skills.",
            }

    def generate_intro_feedback(
        self,
        previous_lesson_metrics: LessonPerformanceMetrics,
        learner_name: str,
        language: str = "english",
    ) -> FeedbackContent:
        """
        Generate intro feedback about previous lesson performance.

        Args:
            previous_lesson_metrics: Metrics from previous lesson
            learner_name: Name of learner
            language: Language code (english, dari, pashto)

        Returns:
            FeedbackContent with strength, weakness, and next_step
        """
        language = language.lower() if language else "english"

        feedback_dict = self.generate_feedback_with_llm(
            previous_lesson_metrics, "intro", learner_name, language
        )

        # Estimate duration (rough heuristic)
        total_words = (
            len(feedback_dict["strength"].split())
            + len(feedback_dict["weakness"].split())
            + len(feedback_dict["next_step"].split())
        )
        estimated_duration = int(total_words * 0.4)  # ~0.4 sec per word
        estimated_duration = min(estimated_duration, self.max_feedback_duration_seconds)
        estimated_duration = max(estimated_duration, self.min_feedback_duration_seconds)

        return FeedbackContent(
            strength=feedback_dict["strength"],
            weakness=feedback_dict["weakness"],
            next_step=feedback_dict["next_step"],
            language=language,
            estimated_duration_seconds=estimated_duration,
            confidence_score=0.85,
        )

    def generate_outro_feedback(
        self,
        current_lesson_metrics: LessonPerformanceMetrics,
        learner_name: str,
        language: str = "english",
    ) -> FeedbackContent:
        """
        Generate outro feedback about current lesson performance.

        Args:
            current_lesson_metrics: Metrics from current lesson
            learner_name: Name of learner
            language: Language code (english, dari, pashto)

        Returns:
            FeedbackContent with summary and encouragement
        """
        language = language.lower() if language else "english"

        feedback_dict = self.generate_feedback_with_llm(
            current_lesson_metrics, "outro", learner_name, language
        )

        # Estimate duration (rough heuristic)
        total_words = (
            len(feedback_dict["strength"].split())
            + len(feedback_dict["weakness"].split())
            + len(feedback_dict["next_step"].split())
        )
        estimated_duration = int(total_words * 0.4)
        estimated_duration = min(estimated_duration, self.max_feedback_duration_seconds)
        estimated_duration = max(estimated_duration, self.min_feedback_duration_seconds)

        return FeedbackContent(
            strength=feedback_dict["strength"],
            weakness=feedback_dict["weakness"],
            next_step=feedback_dict["next_step"],
            language=language,
            estimated_duration_seconds=estimated_duration,
            confidence_score=0.88,
        )

    def format_feedback_for_speech(self, feedback: FeedbackContent) -> str:
        """
        Format feedback content as cohesive speech.

        Args:
            feedback: FeedbackContent from generate_intro_feedback or generate_outro_feedback

        Returns:
            Formatted text ready for text-to-speech delivery
        """
        speech_text = (
            f"{feedback['strength']} {feedback['weakness']} {feedback['next_step']}"
        )
        return speech_text.strip()

    def create_intro_script(
        self,
        previous_lesson_metrics: LessonPerformanceMetrics,
        learner_name: str,
        language: str = "english",
    ) -> dict[str, Any]:
        """
        Create complete intro script for speech delivery.

        Args:
            previous_lesson_metrics: Metrics from previous lesson
            learner_name: Name of learner
            language: Language code

        Returns:
            Script dict with feedback and delivery metadata
        """
        feedback = self.generate_intro_feedback(
            previous_lesson_metrics, learner_name, language
        )

        return {
            "type": "intro",
            "learner_name": learner_name,
            "language": language,
            "feedback": feedback,
            "speech_text": self.format_feedback_for_speech(feedback),
            "delivery": {
                "mode": "one-way",
                "allow_interruption": False,
                "max_duration_seconds": self.max_feedback_duration_seconds,
                "expected_duration_seconds": feedback["estimated_duration_seconds"],
            },
            "timestamp": datetime.utcnow().isoformat(),
        }

    def create_outro_script(
        self,
        current_lesson_metrics: LessonPerformanceMetrics,
        learner_name: str,
        language: str = "english",
    ) -> dict[str, Any]:
        """
        Create complete outro script for speech delivery.

        Args:
            current_lesson_metrics: Metrics from current lesson
            learner_name: Name of learner
            language: Language code

        Returns:
            Script dict with feedback and delivery metadata
        """
        feedback = self.generate_outro_feedback(
            current_lesson_metrics, learner_name, language
        )

        return {
            "type": "outro",
            "learner_name": learner_name,
            "language": language,
            "feedback": feedback,
            "speech_text": self.format_feedback_for_speech(feedback),
            "delivery": {
                "mode": "one-way",
                "allow_interruption": False,
                "max_duration_seconds": self.max_feedback_duration_seconds,
                "expected_duration_seconds": feedback["estimated_duration_seconds"],
            },
            "timestamp": datetime.utcnow().isoformat(),
        }


# ============================================================================
# HELPER FUNCTIONS FOR INTEGRATION
# ============================================================================


def extract_metrics_from_agent_state(agent_state) -> LessonPerformanceMetrics:
    """
    Extract performance metrics from agent state.

    Args:
        agent_state: DaxAgentState instance

    Returns:
        LessonPerformanceMetrics dict
    """
    lesson_context = agent_state.lesson_context or {}
    current_slide = agent_state.current_slide or {}

    # Calculate core metrics
    score_percentage = 0.0
    if lesson_context.get("total_slides", 0) > 0:
        completed = len(lesson_context.get("completed_slides", []))
        score_percentage = (completed / lesson_context["total_slides"]) * 100

    # Extract error types from slide interactions
    error_list = []
    repeated_errors = []
    if current_slide.get("evaluation_metadata"):
        error_list = current_slide["evaluation_metadata"].get("errors", [])
        repeated_errors = [e for e in error_list if error_list.count(e) > 1]

    # Determine speed vs accuracy
    time_per_attempt = 0
    if current_slide.get("attempts", 0) > 0:
        time_per_attempt = (
            lesson_context.get("actual_duration_seconds", 0) / current_slide["attempts"]
        )

    speed_accuracy = "slow_careful"
    if current_slide.get("is_correct"):
        if time_per_attempt < 20:
            speed_accuracy = "fast_right"
        else:
            speed_accuracy = "slow_careful"
    else:
        if time_per_attempt < 20:
            speed_accuracy = "fast_wrong"
        else:
            speed_accuracy = "slow_confused"

    return LessonPerformanceMetrics(
        score_percentage=min(score_percentage, 100.0),
        time_spent_seconds=lesson_context.get("actual_duration_seconds", 0),
        attempts=current_slide.get("attempts", 0),
        errors=ErrorIntelligence(
            error_type="grammar" if not error_list else error_list[0],
            repeated_errors=repeated_errors,
            total_errors=len(error_list),
            unique_errors=len(set(error_list)),
        ),
        fluency=FluentySignals(
            speed_vs_accuracy=speed_accuracy,
            hints_used=current_slide.get("hints_used", 0),
            confidence_trend="improving" if score_percentage > 70 else "stable",
        ),
    )
