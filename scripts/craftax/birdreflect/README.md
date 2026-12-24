# Craftax BIRD + Coordinated Contrastive Reflection (`craftax-4b-bird-reflect`)

Trains `Qwen/Qwen3.5-4B` **from scratch** with:
1. **BIRD-Judge + SPSA Modular Code Reward** (post-leave floor masking, continuous grades, cascade caps, vital-topping plan cap).
2. **Code-maintained spatial landmarks** (`world_board_code_ml = true`, max 16 landmarks) + **BIRD Reader utilization rewards** (`bird_mem_use` + `mem_use` on action tokens).
3. **Coordinated Contrastive Reflection** (`strategy_reflect = true`): siblings rendezvous on a zero-leak contrastive digest and sample `K=8` Style A `CATEGORY + TIP` updates graded in one call by the **BIRD Reflection Judge** (3-level accuracy `0/1/2`, group-relative GRPO via `WRITE_GRPO=1`, only the single top `accuracy==2` winner commits).
   - Supports both `STRATEGY_SCOPE=world` (per-seed strategy) and `STRATEGY_SCOPE=global` (shared cross-world Craftax Strategy Guide).

## Launch on Tamia (4x H100)

```bash
cd "$SCRATCH/factory/agent-rl/prime-rl"
git fetch origin craftax-4b-bird-reflect
SHA=$(git rev-parse --short=9 origin/craftax-4b-bird-reflect)
git worktree add --detach "$SCRATCH/factory/agent-rl/wt-roots-$SHA" origin/craftax-4b-bird-reflect

# Launch global scope (or pass 'world' as first arg):
ACCOUNT=<your_tamia_account> bash "$SCRATCH/factory/agent-rl/wt-roots-$SHA/scripts/craftax/birdreflect/submit_tamia.sh" global 2 200 11:59:00
```

Optional environment overrides (none hardcoded):
- `CLAUDE_JUDGE_TOKEN_FILE` / `CLAUDE_JUDGE_CONFIG_DIR` (defaults to `~/.claude_judge_token` and `~/.claude-judge`)
- `REPO` (auto-detects `$SCRATCH/factory/agent-rl/prime-rl` or `prime-rl-cx`)

## Launch on Lynx (4x B200)

```bash
cd "$SCRATCH/factory/agent-rl/prime-rl"
git fetch origin craftax-4b-bird-reflect
SHA=$(git rev-parse --short=9 origin/craftax-4b-bird-reflect)
git worktree add --detach "$SCRATCH/factory/agent-rl/wt-roots-$SHA" origin/craftax-4b-bird-reflect

# Launch global scope (or pass 'world' as first arg):
bash "$SCRATCH/factory/agent-rl/wt-roots-$SHA/scripts/craftax/birdreflect/submit_lynx.sh" global 4 200 5:59:00
```

Optional environment overrides (none hardcoded):
- `ACCOUNT` (defaults to `mila`), `CLAUDE_JUDGE_TOKEN_FILE` / `CLAUDE_JUDGE_CONFIG_DIR`, `CLAUDE_JUDGE_BIN` / `CODEX_JUDGE_BIN` (auto-detected under `$SCRATCH/factory/judge-bin/`), `EXCLUDE`, `SGL_ATTN` (defaults to `flashinfer`).
