import json
import os
import random

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(_ROOT, "benchmark", "corpus_synthetic.json")

_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

MODEL = "openai/gpt-4o"
TEMPERATURE = 0.9
SEED = 0

PERSONAS = [
    "a night-shift nurse in a mid-sized city, lives with a roommate",
    "a retired schoolteacher who gardens and has three grown children",
    "a warehouse supervisor training for a half marathon",
    "a graduate student in geology who travels for fieldwork",
    "a self-employed plumber with two young kids",
    "a bookshop manager who reads slowly and dislikes crowds",
    "a data analyst who recently moved cities for the job",
    "a chef on their feet twelve hours a day, sleeps badly",
    "a museum guide who paints on weekends",
    "an accountant in tax season, lives alone with a cat",
    "a high-school football coach whose knee is failing",
    "a translator working across three time zones",
    "a bus driver who listens to podcasts on shift",
    "a landscape architect waiting on a planning decision",
    "a pharmacist who volunteers with a food bank",
    "a sound engineer touring small venues",
]

PROMPT = """Write {n} separate memory-worthy exchanges between a person and
an AI assistant, spread across {n_sessions} sessions.

The person: {persona}

Each exchange must be self-contained and assert something specific about the
person's life — a fact, a preference, a plan, a commitment, a frustration, or
something that happened. A reader should understand it without seeing any
other exchange.

Requirements:
- Concrete details, not generalities. "The dishwasher started leaking Tuesday
  and the landlord says Friday" rather than "had some house problems."
- No mid-conversation fragments. Never begin with "True!", "Very much so",
  "Sounds good", or any reply to an unseen turn.
- The assistant response is a brief question or acknowledgement, at most one
  sentence, and never effusive. Good: "Did you get it sorted?" Bad: "That's
  fantastic! How exciting!"
- A consistent voice across sessions, with some subjects recurring.
- Ordinary life. No crises.

Return ONLY a JSON array. Each element:
{{"session_id": <int 1-{n_sessions}>, "user_message": "...", "agent_response": "..."}}

No preamble, no markdown fences."""

def generate_persona(speaker_id, persona, n_sessions=5, per_session=6):
    response = _client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        seed=SEED,
        messages=[{
            "role": "user",
            "content": PROMPT.format(persona=persona, n_sessions=n_sessions,
                                     n=n_sessions * per_session),
        }],
        max_tokens=4000,
    )
    raw = response.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    exchanges = json.loads(raw)

    out = []
    for e in exchanges:
        out.append({
            "speaker": speaker_id,
            "session_id": int(e["session_id"]),
            "user_message": e["user_message"],
            "agent_response": e["agent_response"],
        })
    return out

def run(n_sessions=5, per_session=6):
    all_exchanges = []
    for i, persona in enumerate(PERSONAS, start=1):
        sid = f"S{i:02d}"
        try:
            got = generate_persona(sid, persona, n_sessions, per_session)
        except Exception as exc:
            print(f"{sid}  FAILED: {exc}")
            continue
        all_exchanges.extend(got)
        print(f"{sid}  {len(got):>3} exchanges  ({persona[:40]}...)")

    with open(OUT, "w") as f:
        json.dump(all_exchanges, f, indent=2, ensure_ascii=False)

    speakers = sorted({e["speaker"] for e in all_exchanges})
    print(f"\nwrote {len(all_exchanges)} exchanges from {len(speakers)} speakers")
    print(f"  -> {OUT}")

if __name__ == "__main__":
    run()