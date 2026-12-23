# Experiment 1: Fixed-RL (No-Mem) From Scratch (`0 -> 400` steps)

**Branch:** `origin/craftax-4b-fixedrl` (built on `cdbd7dfed` / `craftax-4b-worldmem-depth`)
**Status (2026-12-23):**
- **Lynx (`fxrl-nomem-lx1..4`):** Primary runner (`4x B200`, 6h chained blocks via `submit_lynx.sh`).
- **Mila (`12380440`–`12380442`):** Racing backup on `long` (`4x 80GB`, Slurm est. start Dec 28). Once Lynx starts cleanly and passes step 10, cancel the Mila backup.
- **Trillium:** Cancelled (`1631638`/`1631639`).
- **Companion run on Mila (Experiment 3 — Oracle-Board Reader Ceiling Test):** 4× single-L40S linear evals (`12378568`–`12378571`, zero judge calls, est. done Dec 24 ~11:00–13:00 ET) testing `trmv2-200` (no board vs code landmarks only vs code landmarks + 10 oracle lessons) and `Base` (+ oracle lessons).

---

## 1. Hypothesis & Why We Are Running This

Our cross-cluster review (2026-12-23) showed that prior RL runs (`trm-v2`, `trnomem40`, `trm-js`, `trm-gw`, `vtvit800`) follow an **inverted-U training curve**:
- **Steps 0 → 200:** Genuine, broad capability gain in linear eval (`base` 6.8–7.3 ach / 22–25% F1 → `trmv2-200` 12.7–13.0 ach / 53–59% F1, `trn-200` 12.0 ach / 28% F1; crafting, combat, torches, and dungeon entry all surge).
- **Steps 200 → 400:** Severe degradation / collapse (`trmv2-400` drops to 9.8 ach, 13% F1, iron pickaxe 18%→0%, torches 14%→0%; `trn-400` collapses to 1.5 ach, 49% `MOVE_UP` / 33% `MOVE_DOWN` / 2% `DO`).

**Root causes targeted by this run (6 bundled fixes on the clean no-memory control):**
1. **`DEPTH_WEIGHT=1` (`DEPTH_DESCENT_POINTS=4`, `DEPTH_REACH_POINTS=2`, `DEPTH_LADDER_POINTS=1.0`):** Verifiable code reward for F1+ monster kills toward the 8-kill ladder unlock (+1 each), descending (+4 kept / +2 reached), and moving closer to an open seen down-ladder (up to +1.0, fixing the current judge's 53/51 ladder-approach coin flip).
2. **`STATE_SURFACE_ONLY=1` + `STATE_VALUE_DELTA=1`:** Eliminates the hidden double death penalty (`state_value` previously zeroed on death, correlating `r ≈ -0.9` with deaths and consuming 35% of `|advantage|`). Only positive tool/station upgrades on F0 are paid.
3. **`KL_COEF=0.01` + tightened `FULL_RULES` rubric (`4b9177f75`):** CPU-offloaded Schulman k3 KL penalty to frozen `Qwen3.5-4B` plus anti-passivity & closed-ladder rubric fixes to stop policy drift.
4. **`TRAJECTORY_STD_FLOOR=0.25`:** Raises `term_std_floor.trajectory` from `0.1` to `0.25` so zero-achievement sibling groups with tiny judge variance cannot be amplified into full-magnitude noise gradients.
5. **`FRESH_SHARE=0.25`:** Keeps 25% of tree expansions on fresh F0 worlds (previously `0`), preventing frontier lock-in, keeping dense crafting/achievement signal alive past step 200, and preventing catastrophic forgetting of F0 crafting.
6. **`CKPT_EVERY=10` (permanent keeps every 50 steps):** Enables linear evals at steps `100, 200, 300, 400` to catch any onset of degradation immediately.

---

## 2. What to Expect & How to Evaluate Progress

> **Caveat on raw per-step means:** Because `FRESH_SHARE=0.25` puts ~25% of segments on fresh F0 worlds, **raw per-step mean achievements / mean floor will look ~20–25% lower** than `FRESH_SHARE=0` runs (`trm-v2`, `trnomem40`, `fzmem40`). Always judge progress by:
> 1. **Per-world best on the 16 starting worlds (seeds 42–57)** (and cumulative F1/F2/F3 worlds reached), and
> 2. **Saved-checkpoint evals** (linear eval at steps `100, 200, 300, 400` + PUCT eval at steps `200, 400`).
>
> Also remember the **2× game-action confound** when comparing against frozen runs (`fznomem40`): trained policies emit ~1.00 action/reply (~40 game actions/seg) vs frozen ~1.93 actions/reply (~77 game actions/seg), so compare equal steps **and** equal cumulative game actions.

### Reference Baselines to Beat
- **`trnomem40` (old trained, no memory):**
  - Training (16 starting worlds): step 200 mean `28.0` / top-8 `36.3` / `6/16` F1 / `0` F2; stalled flat through step 549 (`0` F2 worlds).
  - Linear eval: step 200 = **12.0 ach** (`28.1%` F1 best-of-4); step 400 = **1.5 ach** (`3.1%` F1, collapsed).
  - PUCT eval (150 steps, fresh): step 200 = **5.01% geom** (`17.75` ach, `24.4%` F1 segs); step 400 = **1.07% geom** (`4.70` ach).
- **`fznomem40` (frozen, no memory — ~2× actions/step):**
  - Training (16 starting worlds): step 100 (~0.5M acts) mean `25.1` / top-8 `33.6` / `7/16` F1; step 200 (~1.0M acts) mean `28.9` / top-8 `40.1` / `8/16` F1 / `1` F2; step 400 (~2.0M acts) mean `31.4` / top-8 `45.3` / `2` F2.
  - Linear eval (`Base nomem`, `12282355`): **7.3 ach** (`25.0%` F1).
  - PUCT eval (`Base nomem`, `1586514`): **5.11% geom** (`16.59` ach, `36.7%` F1 segs, `15/20` F1 worlds).

### Expected Milestones (Success Criteria)
| Stage | What Good Looks Like |
|---|---|
| **Steps 1–50 (Sanity)** | `judge_failed = 0` (Haiku `token2` → Codex → Gemini); `forfeits < 0.5/seg`; `turns ≈ 40`; `depth_points` non-zero on F1 segments; KL finite and steady; `DO` share ~14–20%. |
| **Step 100–200 (Early RL)** | Beats `trnomem40` on 16 starting worlds (`≥10/16` F1, 16w mean `>35`, top-8 `>42`). Step-200 linear eval ≥ `12–14` ach and `>35–45%` F1. |
| **Step 200 → 400 (Main Test!)** | **No collapse:** Linear eval stays flat or keeps rising from step 200 → 300 → 400 (`>14–15` ach, `>50%` F1, ideally `>0%` F2; stone/iron tools & torches NOT forgotten). Training reaches **F2+ worlds** (unlike `trnomem40`'s `0` F2). Step-400 PUCT eval beats `trn-200` (`5.01%`) and stays competitive with/beats `Base nomem` (`5.11%`) without losing sibling diversity (`sibExplSD`). |

### Red Flags (Diagnose / Stop Early If Seen)
1. **Pacing / action collapse:** `DO` drops `< 8%` or `MOVE_UP + MOVE_DOWN > 60%`, or `lost > 0.55` on F0.
2. **Signal still dead on F1+:** Within F1+ sibling groups, `depth` term has near-zero spread or `deaths` still accounts for `> 50%` of `|advantage|` (should be fixed by `STATE_SURFACE_ONLY=1` + `STATE_VALUE_DELTA=1` + `DEPTH_WEIGHT=1`).
3. **Judge / proxy failure:** `judge_failed > 5%` (verify Lynx squid proxy `http://squid.lynx.stacc.site:3128` and `/scratch/mila/y/yuns/factory/judge-bin/{claude,codex}`).
4. **KL blowup or freeze:** KL diverging rapidly or model frozen identical to step 0 (check `KL_COEF=0.01` log metrics in `rl.log`).
5. **B200 runtime issue:** Verify `flashinfer` attention backend is active (`EXTRA_ARGS` in `craftax.fixedrl.lynx.sbatch`) and none of the excluded nodes (`lg00601,lg00702,lg00801,lg00802,lg00901,lg01002,lg01201,lg01203`) were allocated.

---

## 3. Submit & Follow-Up Checkpoints on Lynx

```bash
cd /scratch/mila/y/yuns/factory/agent-rl/prime-rl
git fetch origin craftax-4b-fixedrl
git worktree add --detach /scratch/mila/y/yuns/factory/agent-rl/wt-roots-fixedrl origin/craftax-4b-fixedrl
bash /scratch/mila/y/yuns/factory/agent-rl/wt-roots-fixedrl/scripts/craftax/fixedrl/submit_lynx.sh 4 400
```

**Checkpoints to export & eval as they land:** `step_100`, `step_200`, `step_300`, `step_400` in `/scratch/mila/y/yuns/factory/craftax-ckpt/fixedrl-nomem40-lynx/checkpoints/`.
- Run **linear eval** (32 fresh worlds × 4 attempts, `WORLD_BRIEF=0`, 1 GPU, zero judge calls) on `step_100`, `step_200`, `step_300`, `step_400` to plot the exact step-by-step capability curve.
- Run **PUCT eval** (150 steps, fresh seeds, `WORLD_BRIEF=0`, judge off) on `step_200` and `step_400` to verify whether RL now beats frozen `Base nomem` (`5.11%` geom) *inside* tree search as well as linear play.
