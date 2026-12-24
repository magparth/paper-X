"""What each author attempt should be about, so questions differ within and across exams.

A small model asked for "a kinematics question" writes the same textbook problem every time.
The planner agent therefore lists different question ideas for each topic once per exam, from
the user's own syllabus, so this works for any topic. Each attempt gets one idea and a question
shape, chosen from the exam's seed so that a run can be repeated exactly.
"""

import random

from app.exam.models import Brief, DifficultyLevel, Idea

# Ways of asking that suit almost any calculation topic.
SHAPES = {
    "direct": "Ask for the result from the stated data.",
    "backwards": "State the final result and ask for one of the inputs instead (work backwards).",
    "compare": "Describe two situations and ask for the difference or the ratio of a quantity.",
    "stages": "Describe a process in two stages; the second stage starts where the first ends.",
    "condition": "Ask for the value of a parameter that makes a stated condition true.",
}
_SHAPES_FOR = {
    DifficultyLevel.EASY: ["direct", "backwards"],
    # Finding a parameter means solving an equation, which most medium drafts got wrong.
    DifficultyLevel.MEDIUM: ["direct", "backwards", "compare", "stages"],
    DifficultyLevel.HARD: list(SHAPES),
}


def ideas_wanted(topic_slots: int) -> int:
    """Enough ideas for every slot on the topic to get several fresh ones."""
    return min(12, max(6, 3 * topic_slots))


def brief(run_seed: int, topic: str, ideas: list[Idea], difficulty: DifficultyLevel,
          topic_slot: int, topic_slots: int, attempt: int) -> Brief:
    """topic_slot counts earlier slots with this topic, topic_slots all of them.

    Slot k on a topic takes ideas k, k + topic_slots, k + 2*topic_slots, ... so slots on the
    same topic never share an idea until the list runs out.
    """
    order = list(ideas)
    random.Random(f"{run_seed}|{topic}").shuffle(order)
    idea = order[(topic_slot + (attempt - 1) * topic_slots) % len(order)] if order else None
    pick = random.Random(f"{run_seed}|{topic}|{topic_slot}|{attempt}")
    return Brief(idea=idea, shape=SHAPES[pick.choice(_SHAPES_FOR[difficulty])])
