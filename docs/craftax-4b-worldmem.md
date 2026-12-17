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

Tests: `environments/craftax_env/tests/test_world_board.py`, `tests/unit/orchestrator/test_tree_sampler.py`.
