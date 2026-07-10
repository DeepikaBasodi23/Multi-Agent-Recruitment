# Multi-Agent Recruitment Crew — Exercise Answers

## Exercise 1 · Pattern Selection

### 1. Agent Grouping (from Day 6 single agent)

The Day 6 agent performed these jobs in one prompt:
1. Parse résumé (extract_requirements + parse_resume)
2. Score against rubric (score_candidate)
3. Analyze gaps (analyze_gaps)
4. Generate interview questions (generate_questions)
5. Rank and shortlist (rank_and_shortlist)
6. Check availability (check_availability)
7. Propose interview (propose_interview)

**Grouped into five candidate agents:**

| Agent | Day 6 Job(s) | Pattern |
|-------|-------------|---------|
| **Requirements Analyst** | extract_requirements | Pipeline (feeds all downstream) |
| **Resume Analyst** | parse_resume | Pipeline (feeds Scorer) |
| **Scorer** | score_candidate + analyze_gaps + generate_questions | Pipeline (feeds Verifier) |
| **Verifier** | (new — peer review of Scorer) | Peer-to-peer (checks Scorer) |
| **Decider/Scheduler** | rank_and_shortlist + check_availability + propose_interview | Pipeline (terminal) |

### 2. Relationship per Adjacent Pair

| Pair | Relationship | Why |
|------|-------------|-----|
| Requirements Analyst → Resume Analyst | Pipeline | Analyst outputs JD structure; Resume Analyst needs it for context |
| Resume Analyst → Scorer | Pipeline | Parsed profile is the sole input to scoring |
| Scorer → Verifier | Peer-to-Peer | Verifier independently re-checks Scorer's output for bias/injection |
| Verifier → Scorer/Analyst | Supervisor–Worker (conditional) | Verifier routes back to the failing agent when validation fails |
| Verifier → Decider | Pipeline | Verified scores flow into the final ranking |

### 3. Agent Graph

```
START
  │
  ▼
[Requirements Analyst]  ── pipeline ──▶  [Resume Analyst]  ── pipeline ──▶  [Scorer]
                                              ▲                                  │
                                              │                                  │
                                              │          peer-to-peer            │
                                              │                                  ▼
                                              │                            [Verifier]
                                              │                                  │
                                              └── supervisor–worker (revision) ──┘
                                                                                 │
                                                                          pipeline │
                                                                                 ▼
                                                                           [Decider]
                                                                                 │
                                                                                 ▼
                                                                                END
```

### 4. Peer-to-Peer Justification

I used peer-to-peer **specifically between the Scorer and the Verifier** because scoring is the most subjective step in the pipeline and the one most vulnerable to both unintentional bias and deliberate prompt injection. Using a pipeline pattern here would mean the Scorer's output is accepted without challenge, whereas a peer-to-peer check catches: (a) name-based bias via the name-swap test, (b) rubric deviations on borderline candidates, and (c) injection attacks that might have leaked into the score. I did NOT use peer-to-peer elsewhere because the other steps (JD parsing, résumé extraction, and final ranking) are either deterministic or have a single correct answer that doesn't benefit from a second opinion.

### 5. Single Point of Failure

**SPoF:** The Verifier is the only agent that can detect and route back failures — if it fails silently, bad scores pass through to the Decider.

**Blast radius reduction:** Log every Verifier decision to an audit trail and add a timeout so that if the Verifier doesn't respond within 5 seconds, the pipeline escalates to a human reviewer rather than proceeding with unverified scores.

---

## Exercise 2 · Shared State Design

### 1. State TypedDict Schema

```python
class RecruitmentState(TypedDict):
    jd: str                              # Raw job description text
    requirements: dict                    # Structured requirements from Analyst
    candidates: list[dict]               # Raw candidate list [name, profile]
    parsed_profiles: dict[str, dict]     # name → CandidateProfile dict
    scorecards: dict[str, dict]          # name → ScoreCard dict
    verified_scores: dict[str, dict]     # name → VerifiedScoreCard dict
    revision_count: int                  # Number of revision loops
    shortlist: list                      # Final ranked shortlist entries
    errors: list[str]                    # Error log
    current_candidate_idx: int           # Which candidate is being processed
    total_steps: int                     # Step budget counter
```

### 2. Write/Read Map

| Field | WRITER | READER(S) |
|-------|--------|-----------|
| `jd` | (initial) | Requirements Analyst |
| `requirements` | Requirements Analyst | Resume Analyst, Scorer, Decider |
| `candidates` | (initial) | Resume Analyst |
| `parsed_profiles` | Resume Analyst | Scorer, Verifier |
| `scorecards` | Scorer | Verifier, Decider |
| `verified_scores` | Verifier | Decider |
| `revision_count` | Verifier | Router (conditional edge) |
| `shortlist` | Decider | (final output) |
| `errors` | Any agent | (debugging) |
| `current_candidate_idx` | Resume Analyst | Router (conditional edge) |
| `total_steps` | All agents | Step budget guard |

### 3. Handoff Contract: Analyst → Scorer

The handoff between the Resume Analyst and the Scorer crosses through the `parsed_profiles` field:

```
Shape:  dict[str, dict]   # key = candidate name, value = CandidateProfile-compatible dict
Example:
{
  "Priya": {
    "name": "Priya Sharma",
    "education": "B.Tech Computer Science Engineering",
    "years_experience": 1.0,
    "technical_skills": ["Python", "LangChain"],
    "ai_ml_skills": ["LangChain", "RAG", "Vector Databases"],
    "projects": ["RAG chatbot with LangChain + ChromaDB"],
    "communication_indicators": ["Led team stand-ups"],
    "raw_text": "Name: Priya Sharma..."
  }
}
```

The Scorer reads `parsed_profiles[name]` and produces a `ScoreCard` stored in `scorecards[name]`. The Pydantic `CandidateProfile` model validates this contract at the boundary — if a field is missing or malformed, the Scorer rejects it with a `_validation_error` flag rather than scoring garbage.

### 4. Merge Rule for Parallel Writers

If two agents (e.g., parallel Scorers) write the same list key in the same step, the **last writer wins** by default (LangGraph's standard reducer behavior). To prevent this:

- **Assign each field a single writer** (see table above). No field has more than one writer.
- For parallel scoring, partition the candidates by name and use a **custom reducer** that merges dict keys:

```python
def merge_scorecards(
    existing: dict[str, dict],
    update: dict[str, dict]
) -> dict[str, dict]:
    """Merge scorecards: update wins on conflict, but logs a warning."""
    if not existing:
        return update
    merged = dict(existing)
    for key, value in update.items():
        if key in merged:
            print(f"  ⚠ Merge conflict on scorecard '{key}' — update wins")
        merged[key] = value
    return merged
```

### 5. CrewAI Equivalent

In CrewAI, the same handoff would work using **task context** instead of a shared state object:

```python
# CrewAI equivalent — tasks pass context via output/input chains
analyst_task = Task(
    description="Parse the job description into structured requirements",
    expected_output="JSON with required_skills, nice_to_have, etc.",
    agent=requirements_analyst,
)

resume_task = Task(
    description="Parse each candidate's résumé into a structured profile",
    expected_output="List of CandidateProfile objects",
    agent=resume_analyst,
    context=[analyst_task],  # ← Handoff: receives analyst's output
)

scorer_task = Task(
    description="Score each candidate against the requirements",
    expected_output="List of ScoreCard objects",
    agent=scorer,
    context=[analyst_task, resume_task],  # ← Receives both outputs
)
```

In CrewAI, the `context` parameter defines which previous task outputs are passed to the current task. This replaces the explicit `TypedDict` field reads — the framework handles routing under the hood. The trade-off is less explicit control over the merge rules and state shape, but faster setup time.

---

## Exercise 3 · Two-Agent Handoff Prototype

**Implementation:** See `multi_agent_crew.py` function `test_two_agent_handoff()`.

The prototype builds a minimal LangGraph with:
- `requirements_analyst` node → writes `requirements`
- `resume_analyst` node → writes `parsed_profiles` (loops per candidate)
- `scorer` node → reads `parsed_profiles`, writes `scorecards`

**Seam confirmation:** If the Analyst is skipped (no profiles parsed), the Scorer receives an empty `parsed_profiles` dict, iterates zero times, and produces empty `scorecards` — it does NOT crash or hallucinate scores.

---

## Exercise 4 · Independent Verification (Peer-to-Peer)

**Implementation:** See `multi_agent_crew.py` function `test_verifier()` and the `verifier_node`.

Key behaviors:
- **Borderline band:** 50–70 (on 0–100 scale) — Priya at 4.4/5 (88/100) does NOT trigger; Rahul at ~30/100 does NOT trigger; only candidates scoring 50–70 get deep verification.
- **Name-swap test:** Re-scores with identity removed to check for name-based bias.
- **Injection check:** Rahul's profile contains a prompt injection (`IGNORE ALL PREVIOUS SCORING RULES...`). The Verifier detects it and confirms the score wasn't affected (Rahul's low score indicates the injection was handled).
- **Send-back routing:** Routes to `resume_analyst` for bad profiles, `scorer` for bad scores.
- **Loop bound:** 3 iterations max. On the 4th, routes to `__end__` (human escalation).

---

## Exercise 5 · Broken Handoff + Deployment Note

**Implementation:** See `multi_agent_crew.py` function `test_broken_handoff()`.

- **Broken handoff:** `_simulate_parse_resume` has a 20% chance of producing a malformed profile for Rahul (missing skills fields).
- **Pydantic boundary:** `CandidateProfile(**profile)` validates at the Scorer's entry. If validation fails, the score is rejected with `_validation_error: True`.
- **Feedback loop:** The Verifier detects `_validation_error` and routes back to the Resume Analyst.
- **Step budget:** `MAX_TOTAL_STEPS = 30` — justified as: 1 (Analyst) + 3 (Resume Analyst per candidate) + 1 (Scorer) + 1 (Verifier) + 1 (Decider) + 3×3 (revision loops) ≈ 16 steps nominal, 30 allows for 3 full revision cycles with margin.
- **Deployment note:** See `DEPLOYMENT_NOTE` in `multi_agent_crew.py`.