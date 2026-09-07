from dataclasses import dataclass, field

# The seven relational memory types.
MEMORY_TYPES = (
    "fact",
    "preference",
    "promise",
    "conflict",
    "emotional_state",
    "relationship_update",
    "narrative_event",
)

@dataclass
class MemoryMetadata:
    memory_id: str
    speaker: str
    session_id: int
    turn_index: int
    timestamp: float
    type: str
    salience: float
    importance: float
    presentation_log: list[float] = field(default_factory=list)

    def __post_init__(self):
        if self.type not in MEMORY_TYPES:
            raise ValueError(
                f"Unknown memory type {self.type!r}. "
                f"Must be one of {MEMORY_TYPES}."
            )
