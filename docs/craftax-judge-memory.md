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

Rules and the brief are written in the trajectory judge's sibling-group call (no extra call). The prompt gains the
book's rules for the start floor with their counts, the rules that fired in each branch, the brief the branches
read, and the two writing rubrics; the JSON gains `"rule"` and `"brief"`, either may be null. The leader of the call
checks and stores them (`CraftaxEnv._judge_writes`); the verdict carries what happened (`writes`). A shown rule a
branch ignored with no reason in its log counts against its `choice` grade.

A brief is replaced only if nobody wrote one since the judge read it (version check).

## Knobs (`env.*`)

| Knob | Default | Meaning |
|---|---|---|
| `rule_book` | false | the rule book: checking, showing, counting; the judge writes when the trajectory judge is on |
| `rule_show_share` | 0.5 | chance an active rule is shown on an occasion |
| `rule_weight` | 0 | weight of the `rules` reward: share of closed occasions of active and learned rules whose consequence came |
| `world_brief` | false | the brief in the system prompt; the judge may replace it |
| `world_brief_words` | 120 | a longer brief is refused |

Files: `<state_dir>/rule_book/book.json` (+ `.log.jsonl`: entries and status changes) and
`<state_dir>/world_brief/<seed>.json` (+ `.log.jsonl`). Metrics: `rules_live`, `rules_fired`, `rules_shown`,
`rules_closed`, `rules_score`, `rule_lines`, `world_brief_version`, `judge_rule_proposed`, `judge_rule_entered`,
`judge_brief_proposed`, `judge_brief_written`. The episode row has `rules` (every occasion).

With `advantage_mode = "per_term"` give `rules` a std floor (`term_std_floor`), as for progress.

## Not built yet

- The notes keep their PLAN + SURVIVAL form. Moving durable SURVIVAL rules to the book and checking the PLAN
  against the brief at write time are the next steps on the notes side.
- The judge writes only in the RL pipeline's group call, not in the in-env beam.
- A rule's counts are never aged, though the policy changes under them.
- A resumed run must carry `rule_book/` and `world_brief/` with its state dir.
- No run yet: the writing rubrics have not met a real judge, and the job scripts do not set the knobs.

Tests: `environments/craftax_env/tests/test_rule_book.py`.
