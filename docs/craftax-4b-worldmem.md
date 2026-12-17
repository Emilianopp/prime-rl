# Craftax 4B Single-World Collaborative Memory (`craftax-4b-worldmem`)

Started 2026-12-17. Base: `craftax-4b-memory` (`6bd772cd0`) + cherry-picked `water_feedback` (`6685a64e7` from `craftax-deep-nomem`).

## Motivation

- **Clear Note vs. Memory separation:**
  - **Notes (short-term, branch-specific):** strictly `PLAN + STATE` (`notes_findings = false`, `notes_state = true`). `PLAN` holds the next steps for this branch's next 40-turn segment; `STATE` holds 1–2 lines of branch-local working state not shown in the game record.
  - **World Memory (long-term, single-world shared):** one collaborative store per world (`<state_dir>/world_brief/<seed>.json`) under `world_brief_mode = "board"`. Every tree node reads it at segment start (`WORLD MEMORY` in the system prompt) and proposes a tiny 3-slot delta at **every** segment end (`MILESTONE` / `LANDMARK` / `LESSON`, or `keep`/`none`).
- **4B-friendly authoring & judge-filtered entry:**
  - Drops 4B-authored `RULE BOOK` DSL (`rule_book = false`), which had a 0.57% acceptance rate in `fir-11057670`.
  - Additive slot merging eliminates full-brief rewrite churn without starving multi-agent sharing across branches.
  - Code checks coordinates (`VIEW_REACH = 5`), wrong ladders (`ladders_wrong`), player-built stations (excluded from permanent landmarks), fake turn counts, and duplicates.
  - One group judge call (`trajectory.check_board`) scores surviving sibling candidates on **0–3** (`grounded`, `new`, `useful`, `contradicted`, `duplicate_of`) and admits entries with `score >= world_board_min_score` (default `2`). Sibling rewards are order-invariant (`+1.0` for 3, `+0.5` for 2, `-write_penalty` for 0/contradicted/unreadable, `0.0` for keep/none/1), trained via `absolute_terms = ["write"]`.
- **Non-guided testbed (`SEGMENT_TURNS = 40`):**
  - `guide = false`, `floor_guide = false`, `trajectory_guide = false`, `world_map = false`, `exploration_aid = false`.
  - `plan_next` (`guided = false`) no longer forces `F0_KIT` (`make_stone_pickaxe` / `make_stone_sword`) before F0 descent; it aligns `PLAN_PROMPT` (`plan_prompt_next`) with atomic subgoal 1 and urgent-vital-first rules while accepting standard F0 tech progression.
- **Plan-following via calibrated `choice` rubric (`trajectory_plan_choice = true`):**
  - Evaluates the parent plan's subgoal 1 validity at segment start and shows it to the trajectory judge.
  - When subgoal 1 is valid and actionable, working on it (or handling urgent survival first) earns `choice = 3`, while ignoring it without a log-backed reason caps `choice <= 2`. When invalid/missing, falls back to best open progress.
  - Combined with calibrated `safety` (`910878f02`), `trajectory_grade_weights` (`de04cdac6`), and `trajectory_waste_cap = 1`.
- **Deep-world protection (`protect_deepest_worlds = 4`):**
  - Exempts the top-`k` deepest active worlds (above F0) from `world_patience` retirement and `world_cull_every`.

## Knobs (`env.*` & `curriculum.sampler.*`)

| Knob | Default | Meaning |
|---|---|---|
| `env.world_brief_mode` | `"brief"` | `"board"` enables additive `MILESTONE / LANDMARK / LESSON` single-world memory asked at every segment end |
| `env.world_board_min_score` | `2` | Minimum judge score (0–3) for a grounded, new, useful item to enter the shared board |
| `env.world_board_max_landmarks` | `6` | Max landmarks per world (evicts oldest shallow-floor landmark first) |
| `env.world_board_max_lessons` | `6` | Max lessons per world (evicts oldest first) |
| `env.trajectory_plan_choice` | `false` | Show start-of-segment `plan_next` check to the trajectory judge and grade plan-following & memory use in `choice` |
| `env.water_feedback` | `false` | Tell stone holders blocked by water how to cross (`PLACE_STONE`, then mine) |
| `curriculum.sampler.protect_deepest_worlds` | `0` | Top-`k` deepest active worlds (> F0) exempt from `world_patience` and `world_cull_every` |

## Core 2×2 Matrix (All Non-Guided, `SEGMENT_TURNS = 40`)

Config presets in `jobs/worldmem-1217/`:
- `x-fz-nomem40.txt`: Frozen (`LR=0 NO_TRAINER=1`), Notes (`PLAN+STATE`) only
- `x-fz-mem40.txt`: Frozen (`LR=0 NO_TRAINER=1`), Notes + Single-World Board (`world_brief_mode=board`)
- `x-tr-nomem40.txt`: Trained (GRPO), Notes (`PLAN+STATE`) only
- `x-tr-mem40.txt`: Trained (GRPO), Notes + Single-World Board (`world_brief_mode=board`)

## Offline Rubric Calibration (2026-12-17, `gemini-3.5-flash-lite`)

Scripts and logs live in `jobs/worldmem-1217/cal/` (`boardcal.py`, `choicecal.py`) on `groups-v3` (F0/F1/F2):

- **Board memory judge (`check_board` / `BOARD_CHECK`, N=16 groups, 8 repeats):**
  - Initial `boardcal` caught three real issues before full runs: (1) Gemini flagged sibling duplicates (`L2 duplicate_of="L1"`) accurately (15/16) but downgraded `L2`'s score to `1` (`0/16` passed -> order-dependent reward); (2) trivial single tree/stone tiles passed `4/16`; (3) Gemini occasionally flipped the redundant `useful` boolean to `false` while giving `score=3` ("essential for progression").
  - Fix in `trajectory.py`: tightened `BOARD_CHECK` anti-paraphrase & trivial-tile wording, inherited passing quality deterministically when `duplicate_of` points to a passing sibling of the same kind, and made `q >= min_score` the authoritative usefulness gate alongside `grounded`, `new`, and `not contradicted`.
  - Calibrated result (`v3`/`v4`): true landmarks `15-16/16` (94-100%), sibling duplicates `15-16/16` (100% `duplicate_of="L1"`), true lessons `16/16` (100%), valid milestones `7/7` (100%); adversarial false positives: `0/8` stale milestones, `0/8` duplicate milestones, `0/16` board-dup landmarks, `0/16` wrong ladders (`16/16` contradicted), `0/16` trivial tiles, `0/16` generic filler lessons, `0/16` hallucinated lessons (`16/16` contradicted), `1-2/16` paraphrased board-dup lessons. Repeat exact agreement: `90.5-92.9%` (`97.6%` score within ±1).
- **Plan-following `choice` rubric (`trajectory_plan_choice` / `PLAN_CHOICE_RULES`, N=32 groups, 10 repeats):**
  - On valid-plan groups (`subgoal 1` done vs ignored): `choice` gap widened (`+1.25 -> +1.31`), pairwise separation `done > none` reached **100.0% (61/61)** while cutting ties from 13 to 5.
  - On invalid-plan groups (urgent vital crisis ignored by subgoal 1): `alive+progress` kept `2.36` vs `died 0.95` (no unfair penalty for deviating from a bad plan).
  - Downstream `nmguide` child-outcome pairwise agreement with `{advance:2.0, choice:1.5, prospect:1.0, safety:0.5, waste:0.25}` (`waste_cap=1`): **0.833 (5/6)** vs `0.667 (4/6)` without `PLAN_CHOICE_RULES` and `0.800 (4/5)` equal-weighted.
  - Repeat pairwise agreement: `choice` **100.0% (120/120)**, `advance` **99.2% (120/121)**, `prospect` **100.0% (123/123)**, weighted composite **95.7% (177/185)**.

Tests: `environments/craftax_env/tests/test_world_board.py`, `tests/unit/orchestrator/test_tree_sampler.py`.
