# Craftax 4B Single-World Collaborative Memory (`craftax-4b-worldmem`)

Started 2026-12-17. Base: `craftax-4b-memory` (`6bd772cd0`) + cherry-picked `water_feedback` (`6685a64e7` from `craftax-deep-nomem`).

## Motivation

- **Clear Note vs. Memory separation:**
  - **Notes (short-term, branch-specific):** strictly `PLAN + STATE` (`notes_findings = false`, `notes_state = true`). `PLAN` holds the next steps for this branch's next 40-turn segment; `STATE` holds 1–2 lines of branch-local working state not shown in the game record.
  - **World Memory (long-term, single-world shared):** one collaborative store per world (`<state_dir>/world_brief/<seed>.json`) under `world_brief_mode = "board"`. Every tree node reads it at segment start (`WORLD MEMORY` in the system prompt) and proposes a tiny 3-slot delta at **every** segment end (`MILESTONE` / `LANDMARK` / `LESSON`, or `keep`/`none`).
- **4B-friendly authoring & judge-filtered entry:**
  - Drops 4B-authored `RULE BOOK` DSL (`rule_book = false`), which had a 0.57% acceptance rate in `fir-11057670`.
  - Additive slot merging eliminates full-brief rewrite churn without starving multi-agent sharing across branches.
  - Code checks coordinates (`VIEW_REACH = 5`), wrong ladders (`ladders_wrong`), player-built stations (excluded from permanent landmarks), fake turn counts, multi-coordinate semicolon cramming, duplicates, and caps plain common resources (`water`/`coal`/`iron`/`lava`) at **1 per floor** (high-value features like ladders, chests, fountains, enchantment tables, and gems are uncapped).
  - One group judge call (`trajectory.check_board`) scores surviving sibling candidates on **0–3** (`grounded`, `new`, `useful`, `contradicted`, `duplicate_of`) and admits entries with `score >= world_board_min_score` (default `2`, capped at max 2 new landmarks & 2 new lessons persisted per group call). Sibling rewards are order-invariant (`+1.0` for 3, `+0.5` for 2, `0.0` for honest `keep`/`none`, `-write_repeat_penalty` [`-0.10`] for code- or judge-refused repeats/paraphrases/filler/mob/terrain/station proposals, `-write_penalty` [`-0.25`] for hallucinated/contradicted/unreadable), trained via `absolute_terms = ["write"]`.
- **Non-guided testbed (`SEGMENT_TURNS = 40`):**
  - `guide = false`, `floor_guide = false`, `trajectory_guide = false`, `world_map = false`, `exploration_aid = false`.
  - `plan_next` (`guided = false`) no longer forces `F0_KIT` (`make_stone_pickaxe` / `make_stone_sword`) before F0 descent; it aligns `PLAN_PROMPT` (`plan_prompt_next`) with atomic subgoal 1 and urgent-vital-first rules while accepting standard F0 tech progression.
- **Trajectory-judged end-of-segment notes (`trajectory_notes_grade = true`):**
  - Grades each branch's end-of-segment `<notes>` (`PLAN + STATE`) on **0–3** inside the existing `CraftaxTrajectoryJudge` group call (0 extra API calls), routing `notes / 3.0` exclusively to `<notes>` reply tokens (`request_term_routing`) without affecting gameplay `trajectory_score`.
  - Prevents collapsed one-line `"enter_<floor> go down the ladder"` plans on F1–F3 when ladders are locked (`< 8/8` kills) or unseen, and rescues valid plans falsely rejected by rigid `plan_next`.
  - Keeps deterministic code guardrails: `missing_notes_penalty = 1.0`, `plan_places`, and hard clamp `notes_cap = 0` (`plan_check.notes_crisis_cap`) whenever notes/PLAN are empty or subgoal 1 ignores an urgent end-state crisis (`food/drink/energy <= 2` or `HP <= 3`).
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
| `env.world_board_max_landmarks` | `6` | Max landmarks per world (`16` in `mem40` presets). Evicts unpinned shallowest-floor oldest first; down-ladders and enchantment tables are pinned. |
| `env.world_board_max_lessons` | `6` | Max lessons per world (`12` in `mem40` presets). Evicts shallowest-floor oldest first (deeper-floor and floorless general rules survive F0 notes). |
| `env.world_board_judge` | `true` | `false` skips `check_board` and admits candidates passing deterministic `brief.py` checks (zero-judge autonomous eval); decoupled from `trajectory_weight` so board-only eval also works with `trajectory_weight = 0`. |
| `env.trajectory_plan_choice` | `false` | Show start-of-segment `plan_next` check to the trajectory judge and grade plan-following & memory use in `choice` |
| `env.trajectory_notes_grade` | `false` | Grade end-of-segment `<notes>` (`PLAN+STATE`) 0–3 inside the trajectory group call, routed only to `<notes>` tokens with deterministic crisis cap (`notes_crisis_cap`) |
| `env.write_repeat_penalty` | `0.0` | Small penalty (`0.10` in presets) on rejected repeat/paraphrase/filler/junk `<memory>` slots so honest `keep`/`none` (`0.0`) strictly beats repeat spam (`-0.10`) > hallucinated (`-0.25`) |
| `env.water_feedback` | `false` | Tell stone holders blocked by water how to cross (`PLACE_STONE`, then mine) |
| `curriculum.sampler.protect_deepest_worlds` | `0` | Top-`k` deepest active worlds (> F0) exempt from `world_patience` and `world_cull_every` |

## Core 2×2 Matrix (All Non-Guided, `SEGMENT_TURNS = 40`)

Config presets in `jobs/worldmem-1217/` (3-tier judge chain: **`claude_cli:haiku` → `codex_cli:gpt-6-luna` → `openai:gemini-3.5-flash-lite`**, split across Mila and UdeM Claude accounts):
- `x-tr-mem40.txt`: Trained (GRPO), Notes + Single-World Board (`world_brief_mode=board`) — Mila (`~/.claude_judge_token`)
- `x-tr-nomem40.txt`: Trained (GRPO), Notes (`PLAN+STATE`) only — UdeM (`~/.claude_judge_token2`)
- `x-fz-mem40.txt`: Frozen (`LR=0 NO_TRAINER=1`), Notes + Single-World Board (`world_brief_mode=board`) — UdeM (`~/.claude_judge_token2`)
- `x-fz-nomem40.txt`: Frozen (`LR=0 NO_TRAINER=1`), Notes (`PLAN+STATE`) only — UdeM (`~/.claude_judge_token2`)

## 1-GPU Evaluation Suite (`jobs/worldmem-1217/eval_submit.sh`)

Supports **Mila (`1×L40S` / `1×A100L`)** and **Trillium (`compute`, `1×H100`)** on both **fresh seeds (`TRAIN_SEED=10000`)** and **train seeds (`TRAIN_SEED=42`)**, starting from empty boards:
- **PUCT Tree Search (`mode=puct`):** `craftax.eval.mila.sbatch` / `craftax.eval.trillium.sbatch` (`NO_TRAINER=1`, `TRAJECTORY_WEIGHT=0`, `INFLIGHT=32`). Supports `judge=off` (autonomous zero-judge code-only board) and `judge=board` (`check_board` only, no trajectory judge).
- **Linear & Sequential Multi-Try (`mode=linear`):** `craftax_env/eval_linear.py` via `craftax.linear.{mila,trillium}.sbatch` — no PUCT branching or state cloning across attempts (`--attempts 1` single-try or `--attempts 4` respawn-with-memory sharing only `WORLD MEMORY` across fresh spawns on the same seed).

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
- **Trajectory-judged `notes` rubric (`trajectory_notes_grade` / `NOTES_GRADE_RULES`, `notescal.py`, N=16 real F0–F3 groups from Trillium Base-4B smoke `1583195`, 8 repeats, 8 F1–F3 controlled contrasts):**
  - Zero gameplay contamination: base vs with-notes composite pairwise agreement **90.0% (314/349)** (vs **91.7%** base repeat noise; `advance`/`choice` MAE smaller than repeat noise); with-notes composite repeat pairwise agreement **99.3% (139/140)**.
  - Controlled contrasts on F1–F3: `good_concrete` mean **2.25** vs `collapsed_ladder` **0.38** (raw **1.00**, **`good > collapsed = 8/8 = 100.0%`**), `vague_filler` **0.88** (`7/8 = 87.5%`), `bad_impossible` **0.50** (**`good > bad = 8/8 = 100.0%`**).
  - Real Base-4B F0–F3 notes (`n=128`): rescued **29** valid plans falsely rejected by rigid `plan_next`, caught **13** weak/collapsed plans that passed `plan_next`, and deterministic `notes_crisis_cap` clamped **18/20** urgent vital/HP-ignoring notes where raw LLM gave 1–2 straight to `0`.
  - Repeat reliability on `notes`: exact **82.8% (53/64)**, within ±1 **100.0%**, pairwise ranking agreement **100.0% (64/64)**.
- **Claude Haiku (`claude_cli:haiku`, `CLAUDE_JUDGE_EFFORT=medium`) head-to-head vs `gemini-3.5-flash-lite`:**
  - `notescal` (same 16 real F0–F3 groups / 56 calls): near-zero gameplay contamination (`waste` `+0.008` / `97.7%` exact vs Flash-Lite `+0.438` / `47.7%`; `safety` `82.8%` vs `63.3%`; `prospect` `77.3%` vs `64.8%`; `advance` `76.6%` vs `64.8%`), raw crisis catching **`16/20 (80%)`** vs `2/20 (10%)`, **`8/8 (100%)`** across all three synthetic contrasts (`good > collapsed`, `good > vague`, `good > bad_impossible`, with `bad_impossible` raw `0.00` and `collapsed` raw `0.25`), base repeat composite pairwise **`95.7%`**, `notes` repeat pairwise **`97.0%`** (`100.0%` within ±1).
  - `boardcal` (12 groups, 4 repeats): **`0/84 (0.0%)`** adversarial false positives, **`12/12 (100%)`** true landmarks & sibling `duplicate_of="L1"`, repeat exact `passes` **`95.2%`**, exact `score` **`95.2%`**, `contradicted` **`100.0%`**, within ±1 **`100.0%`**.
  - Selected as primary judge with 3-tier fallback (`claude_cli:haiku` → `openai:gemini-3.5-flash-lite` → `codex_cli:gpt-6-luna`), split 2+2 across both Claude accounts.
- **Trillium Base-4B F0–F3 smoke (`1583195`, `NO_TRAINER=1`, `vtv800` worlds, 399 segs across F0=93, F1=87, F2=192, F3=27):**
  - `399/399` clean `PLAN+STATE` notes (`0` `FINDINGS:`), `399/399` valid `<memory>` parse (`0` retries), `384/384` judge calls OK, `16/16` worlds built clean boards with `0` persisted mob/terrain/station landmarks.
  - Simulating `write_repeat_penalty = 0.10` on `1583195` moved `< 0` write outcomes from `6/384 (1.6%)` to `94/384 (24.5%)`, cleanly separating repeat/junk proposals (`-0.10`) from honest `keep`/`none` (`0.0`) while preserving `165/384` positive discoveries (`+0.5`/`+1.0`).

Tests: `environments/craftax_env/tests/test_world_board.py`, `tests/unit/orchestrator/test_tree_sampler.py`.


## 2026-12-19: board fixes after the tr-mem40-v2 audit (steps 0-345)

- **Lessons leave oldest first**, and never in the update that added them. Before, the lowest floor went first and a
  lesson naming no floor counted as the deepest: 257 of 1,034 admitted lessons left in the update that added them and
  254 of the 256 lessons left on the boards named no floor.
- **One try's state is stripped from shared lines** (`brief.strip_try_state`): kill counts ("currently 1/8", "already at
  8/8") from a MILESTONE, bracketed remarks that are not a coordinate ("(just used)", "(open)") from a LANDMARK. Boards
  written earlier are stripped when read. Kills, ladders opened by kills and looted chests belong to one branch.
- **At most 2 fountains per floor**; planted saplings and stalagmites are refused as landmarks.
- **`env.world_board_judge_skip`** (knob `WORLD_BOARD_JUDGE_SKIP`, e.g. `openai`): judge backends the board check never
  uses. The write term is absolute, so its level follows the judge that answers: the Gemini fallback passed 28% of
  lessons, Haiku 9%, Codex 6%. With no judge left the proposals are "unjudged": score 0, nothing stored.


## 2026-12-20: 2×2 Matrix Run Map & `v3kl` Continuation (`4b9177f75`)

All 2×2 cells and the `v3kl` continuation live on this same branch (`craftax-4b-worldmem`), isolated on clusters by commit-stamped worktree copies (`wt-roots-<sha>`) and separate `CKPT_DIR`s (full job log in `jobs/worldmem-1217/race-2x2.txt`):

| Cell | Cluster (Account) | Job IDs | Commits | Notes |
|---|---|---|---|---|
| `tr-mem40-v2` (train + mem) | `fir-emi` → `rorqual` (`yuns`) | `11538571` → `29803162` | `7c81a2ffc` → `4b44e6145` | Stopped & preserved read-only at `step_525` (`rorqual:/scratch/yuns/factory/craftax-ckpt/wm2x2-tr-mem40-v2-r1219` + `runs/craftax-kve-summary/29803162`); linear eval @200 ranked #1 (`12.66` mean / `16.38` best-4 / `53.1%` F1) |
| `tr-nomem40` (train + no mem) | `fir-emi` (`emiliano`) | `11398968` → `11526343` → `11526344` | `9dfb8e169` → `7c81a2ffc` | Linear eval @200 `11.98` (`28.1%` F1); collapsed by @400 (`1.54` ach, `DO = 0%`) |
| `fz-mem40` (frozen + mem) | `rorqual-emi` (`emiliano`) | `29641954` → `29641955` → `29659071` (slot `a`) | `9dfb8e169` | Packed pair on 1 node with `fz-nomem40` |
| `fz-nomem40` (frozen + no mem) | `rorqual-emi` (`emiliano`) | `29641954` → `29641955` → `29659071` (slot `b`) | `9dfb8e169` | Packed pair on 1 node with `fz-mem40` |

### `wm-trm-v3kl` (steps `525 → 1000`, commit `4b9177f75`)
- **Diagnosis of `tr-mem40-v2` Block-2 plateau (`29803162`, steps 350–525):** Judge accurately ranked `new_ach` (`98.7%`) and F1 `dkills` (`97.0%`), but `prospect` (`w=1.0`) was anti-correlated with `new_ach`/`floor`/`exp`/`lit`, `state_value` (`w=1.0`, zeroed on death) inverted exploration/lighting in quiet F1 groups, and `FULL_RULES` gave free `advance` for passive walking toward closed (`< 8/8`) ladders.
- **Code & knob fixes (`4b9177f75`, `knobs-v3kl-*.txt`):**
  - Tightened `FULL_RULES` in `craftax_env/trajectory.py` (no free `advance` for walking toward closed `< 8/8` ladders, anti-passivity cap `advance <= 1` / `choice <= 1` without productive interaction, keep `advance` credit for productive combat/kills/lighting before death).
  - Rebalanced weights: `TRAJECTORY_GRADE_WEIGHTS={advance=2.0,choice=1.5,prospect=0.0,safety=0.25,waste=0.25}`, `STATE_WEIGHT=0.25`, `LIGHT_WEIGHT=0.25`.
  - Added CPU-offloaded base-model KL (`trainer.loss.kl_coef`, `KL_COEF=0.01`): `ref_model` is always loaded from frozen base `Qwen/Qwen3.5-4B` (`loading_from_checkpoint_later=False`, FSDP2 `CPUOffloadPolicy(pin_memory=True)`) — never the resumed checkpoint — adding Schulman `k3` KL on `loss_mask` and logging `base_kl/mean`.
- **Execution:** Resumes from preserved `29803162@step_525` into a brand-new `CKPT_DIR` (`wm2x2-tr-mem40-v3kl`), racing across `rorqual-emi` (`29905113→14`), `trillium` (`1605802→03`), `rorqual` (`29888788→89`), `fir` (`12154624→25`), and `fir-emi` (`12154637→38`).

