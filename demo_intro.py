"""
Demo script to generate intro feedback using the IntroOutroAgent.
Demonstrates how to prepare mock data and generate feedback across languages.
"""

from src.intro_outro_agent import (
    IntroOutroAgent,
    LessonPerformanceMetrics,
    ErrorIntelligence,
    FluentySignals,
    SpeakingMetrics,
)


def create_mock_lesson_metrics() -> LessonPerformanceMetrics:
    """Create comprehensive mock lesson performance data."""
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


def demo_intro_feedback():
    """Generate and display intro feedback for multiple languages."""

    agent = IntroOutroAgent()
    metrics = create_mock_lesson_metrics()

    # Display mock data
    print("\n📊 MOCK LESSON METRICS:")
    print(f"  Score: {metrics['score_percentage']}%")
    print(f"  Time spent: {metrics['time_spent_seconds']} seconds")
    print(f"  Attempts: {metrics['attempts']}")
    print(f"\n  🔴 Errors:")
    print(f"    - Type: {metrics['errors']['error_type']}")
    print(f"    - Repeated: {metrics['errors']['repeated_errors']}")
    print(
        f"    - Total: {metrics['errors']['total_errors']}, Unique: {metrics['errors']['unique_errors']}"
    )
    print(f"\n  📈 Fluency:")
    print(f"    - Speed/Accuracy: {metrics['fluency']['speed_vs_accuracy']}")
    print(f"    - Hints used: {metrics['fluency']['hints_used']}")
    print(f"    - Confidence trend: {metrics['fluency']['confidence_trend']}")
    print(f"\n  🎤 Speaking:")
    print(f"    - Pronunciation: {metrics['speaking']['pronunciation_success_rate']}%")
    print(f"    - Confidence: {metrics['speaking']['confidence_rating']}/5")
    print(f"    - Fluency score: {metrics['speaking']['fluency_score']}")

    # Generate feedback for each language
    languages = ["english", "dari", "pashto"]

    for language in languages:
        print(f"\n{'=' * 80}")
        print(f"INTRO FEEDBACK - {language.upper()}")
        print("=" * 80)

        # Generate intro script
        intro_script = agent.create_intro_script(
            previous_lesson_metrics=metrics,
            learner_name="Ahmad",
            language=language,
        )

        # Display feedback components
        feedback = intro_script["feedback"]
        print(f"\n💪 STRENGTH:")
        print(f"  {feedback['strength']}")

        print(f"\n⚠️  WEAKNESS:")
        print(f"  {feedback['weakness']}")

        print(f"\n🎯 NEXT STEP:")
        print(f"  {feedback['next_step']}")

        # Display delivery metadata
        print(f"\n🎙️  DELIVERY METADATA:")
        print(f"  Estimated duration: {feedback['estimated_duration_seconds']}s")
        print(f"  Confidence score: {feedback['confidence_score']}")
        print(f"  Mode: {intro_script['delivery']['mode']}")
        print(f"  Allow interruption: {intro_script['delivery']['allow_interruption']}")

        # Full speech text
        print(f"\n📝 FULL SPEECH (ready for TTS):")
        print(f"  {intro_script['speech_text']}")


if __name__ == "__main__":
    demo_intro_feedback()
