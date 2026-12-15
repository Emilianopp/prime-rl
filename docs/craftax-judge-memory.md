# Craftax: judge-written memory (branch `craftax-judge-memory`)

Started 2026-12-14. Base: `craftax-nomem-guided` (5e18c6b24) plus the judge-wait patch (b154d4b18). The judge is
available at test time on this branch.

## Why

In the memory runs the 4B policy wrote its own lessons. The filter kept them correct, but 93% of the kept lessons
named no place, the trained policy played the same with real, empty or swapped memory, and no write reward passed
a control (two-week review, section 8). Two readings led here:

- Daw, Niv and Dayan (2005): a trained policy is a cache of action values, cheap and insensitive to told outcomes;
  the judge reading the logs is the slow system that knows what leads to what. Advice that is the same in every
  world gets absorbed by the weights and the text becomes redundant.
- Memory as compiled reasoning: the judge does the expensive abstraction once, code detects the situation, the
  policy acts. A lesson says what happened; a rule says when to do what and how to tell it worked.

## Who writes what

| Store | Scope | Writer | Holds | Shown |
|---|---|---|---|---|
| Game record | branch | code | known places, events, confirmed rules, vitals | as before |
| Rule book (`rulebook.py`) | every world | judge | compiled rules: trigger, behaviour, consequence | the turn a trigger becomes true |
| World brief (`brief.py`) | one world's tree | judge | MILESTONE / BLOCKERS / BRING | system prompt |
| Notes | branch | 4B policy | PLAN (and SURVIVAL), the next steps toward the brief's milestone | child's system prompt |

No keys. A rule names no place (its trigger is made of feature types and counts). The brief names places as the
game writes them, `F1 (12,30)`: the same seed is the same map, so a coordinate is already one identity for every
branch of a world. Code refuses a brief that names a coordinate none of the call's branches was given or walked, so
the judge's full view of the map never reaches the policy.

## The line between memory and harness

Code may tell the policy **when** a judge-written rule applies. It never names the next action and never steps the
policy through a procedure. A rule gives the trigger, one sentence of behaviour and a "done when"; the steps are the
policy's, and the reward checks only the consequence. The cue is a scaffold: it is shown on a random share of the
occasions, and the consequence is paid on all of them.

## A rule

```
floor   2 (or any)
when    underground and dark>=50 and torches>=1 and no near enemy
do      PLACE_TORCH before exploring further.
done    seen up 8
within  6 turns
why     A and C placed a torch and found the ladder; the others walked in the dark
```

`when` and `done` are conditions the game checks (`rulebook.parse`, `rulebook.facts`):

- counts compared with a number: items, vitals, `kills` (this floor), `xp`, `dark` (percent of the view unlit),
  `floor`, `achievements`, `seen` (cells seen lit);
- `on F<n>`, `underground`, `night`, `asleep`, `ladder open`, `ladder seen`, `on ladder`;
- `near <feature>` (a seen cell within 4 tiles), `near enemy`, `enemy within <n>`;
- `no ` in front of a part negates it;
- in `done` only, a change since the rule fired: `seen up 8`, `energy up 2`, `kills up 1`, `floor up 1`.

A proposal with a part the game cannot check, or a `do` that names no game action, is refused with the reason.

## A rule's life

| Status | Checked | Shown | Paid | Leaves when |
|---|---|---|---|---|
| trial | every turn | never | no | 8 closed occasions: active, or retired if the consequence comes 90% of the time anyway |
| active | every turn | `rule_show_share` of occasions | yes | 24 shown + 24 hidden: retired if shown does worse; 72 + 72: learned or retired |
| learned | every turn | never | yes | stays |
| retired | no | no | no | - |

Also retired: a rule that fires on more than 20% of its turns (advice, not a rule) or fewer than 3 times in 3,000.
Limits are `rulebook.Limits` (12 active and 6 trial rules per floor tag). The trial stage is the backtest: it gives
the firing rate and the rate of the consequence with nothing shown, before the policy ever sees the rule.

A rule fires when its trigger turns from false to true, and not again while its last occasion is open. An occasion
closes when `done` holds, after `within` replies, or at a death. An occasion whose consequence is already true is
not counted. At most one rule is shown per turn, a rule about vitals or an enemy first. The shown line:

```
[Rule R7, now that underground and dark>=50 and torches>=1 and no near enemy] PLACE_TORCH before exploring
further. Done when: seen up 8, within 6 turns. It held 11 of the 14 times it was shown.
```

Shown against hidden occasions of the same rule is the keep-or-drop evidence. No writer is paid by it.

## The judge

Two calls. The trajectory judge's sibling-group call grades as before; its prompt gains only the book's rules for
the start floor with their counts, the rules that fired in each branch, and the brief the branches read. A shown
rule a branch ignored with no reason in its log counts against its `choice` grade.

Rules and the brief come from a second call, the memory writer (`trajectory.CraftaxMemoryWriter`), made by the
leader of a graded group. It reads what the judge read, the grades, the book and the brief, and answers
`{"rule": ... or null, "brief": ... or null}`. It is not told where a ladder the agent has not seen is. The leader
checks and stores both (`CraftaxEnv._judge_writes`); the verdict carries what happened (`writes`).

Why two calls (Codex gpt-6-luna on 67 rebuilt nmguide groups, 2026-12-14, `jobs/judgemem-1214/replay`): one call
that graded and wrote proposed no rule in 67 groups and a brief in 14 of 43, half of them with the place of an
unseen ladder. The writer alone, on 16 of the groups, gave a rule that passed the check in 15 (11 at medium
effort) and a valid brief in 16. A rule is entered on weaker evidence than the first rubric asked (a contrast
between branches, or a miss all of them share): the shown / hidden counts are what keeps or drops it.

Not every group gets the writer: a group whose world has no brief yet always does, the others with chance
`judge_write_share` (drawn from the node id). The writer runs at `judge_write_effort` on the Codex backend.

A brief is replaced only if nobody wrote one since the writer read it (version check).

The judge's parser puts back a `worked_on` key that Codex drops (`"branch":"B","mined stone ...","advance":0`):
a quarter of its grading answers at medium effort failed to parse without that.

## Knobs (`env.*`)

| Knob | Default | Meaning |
|---|---|---|
| `rule_book` | false | the rule book: checking, showing, counting; the judge writes when the trajectory judge is on |
| `rule_show_share` | 0.5 | chance an active rule is shown on an occasion |
| `rule_weight` | 0 | weight of the `rules` reward: share of closed occasions of active and learned rules whose consequence came |
| `world_brief` | false | the brief in the system prompt; the judge may replace it |
| `world_brief_words` | 120 | a longer brief is refused |
| `judge_write_share` | 0.25 | share of graded groups that get the writer's call (always, while the world has no brief) |
| `judge_write_effort` | high | Codex reasoning effort of the writer's call |
| `notes_state` | false | the notes are PLAN + STATE: no SURVIVAL rules from the policy; STATE is what only this branch knows |
| `plan_brief` | false | the code plan check holds the plan to the brief's MILESTONE and to urgent vitals; the notes reward uses it |
| `rule_form` | rule | `advice` / `outcome`: the replay test's arms: the active rules listed once in the system prompt (as `When ...: do`, or as their `why` lines), nothing shown at the trigger |
| `rule_book_frozen` | false | read the book, never write counts or statuses (replay tests, evaluation) |

Files: `<state_dir>/rule_book/book.json` (+ `.log.jsonl`: entries and status changes) and
`<state_dir>/world_brief/<seed>.json` (+ `.log.jsonl`). Metrics: `rules_live`, `rules_fired`, `rules_shown`,
`rules_closed`, `rules_score`, `rule_lines`, `world_brief_version`, `judge_rule_proposed`, `judge_rule_entered`,
`judge_brief_proposed`, `judge_brief_written`, `judge_write_called`. The episode log row has `rule_book` (the tally and
every occasion: rule, turn, shown, done).

With `advantage_mode = "per_term"` give `rules` a std floor (`term_std_floor`), as for progress.

## The notes (`notes_state`, `plan_brief`)

With the rule book on, the policy stops writing rules. The notes request asks for PLAN and STATE
(`segments.notes_request_state`): STATE is one or two lines of what only this branch knows and the game's record
will not show (work left half done, what failed here, why it left the plan). The judge and the writer read it
where they read SURVIVAL before.

The brief gives the plan something to be right about. The writer begins MILESTONE with the game's name of the
achievement (`enter_sewers: ...`); under `plan_brief` a brief that names none is refused. At the notes turn the
code plan check (`plan_check.against_brief`) adds:

- `on_goal`: 1 if the first subgoal works toward that achievement, 0.5 if only the second does, else 0. Working
  toward it: the achievement itself, a step, material run or search of its requirement chain, an earlier floor on
  the way down, the kills that open this floor's ladder, or something the BRING line asks to hold.
- `vital_first`: with food, drink or energy at 2 or less, whether subgoal 1 restores one of them (that subgoal is
  then set aside for `on_goal`).

The notes reward's code half becomes mean(feasible, on_goal), halved in its second part when an urgent vital is
left out; with no goal in the brief, or one this lineage already has, it stays mean(feasible, on_track).

## A rule's counts age

At `Limits.window` (144) shown or hidden occasions a rule's four occasion counts are halved, so the older half
weighs half. A learned rule whose consequence, unshown, falls 0.15 below `learned_rate` is active again. `propose`
refuses a rule with the floor, trigger kinds and consequence of one the book has (`signature`: thresholds
aside), and a consequence that is a change of 0.

## Not built yet

- The judge's writer runs only in the RL pipeline's group call, not in the in-env beam.
- The writer's budget: at `judge_write_share` 0.25 it adds a quarter to the judge's calls (Codex's weekly limit
  is what binds a run).
- The condition language has no distance to the ladder (`near ladder` was refused in 6 of 42 proposals).
- `rules` uses the default std floor of the per-term advantage (0.1): its values are shares of a few occasions.
- No training run yet. Job knobs (Mila `craftax.eval.mila.sbatch`): RULE_BOOK, RULE_SHOW_SHARE, RULE_WEIGHT,
  WORLD_BRIEF, JUDGE_WRITE_SHARE, JUDGE_WRITE_EFFORT, NOTES_STATE, PLAN_BRIEF; a resume copies `states/rule_book`
  and `states/world_brief`.

Tests: `environments/craftax_env/tests/test_rule_book.py`.
