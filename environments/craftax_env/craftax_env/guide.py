"""GlyphBench Pro's game guide and floor guides, word for word where they are right (taskset.guide, env.floor_guide).

GlyphBench's Pro / Guided Memory harness (VmaxAI/glyphbench, src/glyphbench/pro_harness/) gives the model, on top
of the basic game prompt: guides_craftax.GENERAL_GUIDE + ACTION_SPACE_TEXT in its system prompt, the current
floor's FLOOR_GUIDES entry as the [Focus] of every action turn, the grounding rules of LANDMARK_INSTRUCTIONS, and a
scratchpad seeded with a STRATEGY and a 3-step PLAN (adapters.CraftaxAdapter.initial_scratchpad). This module is that
text as Pro has it (user, 2026-12-11: GlyphBench's own text, as long as it is correct), with only these changes:

- our action names: MOVE_LEFT / MOVE_RIGHT / MOVE_UP / MOVE_DOWN for LEFT / RIGHT / UP / DOWN, MAKE_IRON_ARMOR,
  MAKE_DIAMOND_ARMOR, ENCHANT_ARMOR for the ..._ARMOUR names;
- wrong for the game (the installed craftax package):
  * "sleeping multiplies incoming damage by 2.5" / "2.5x damage while asleep": melee hits do 3.5 times the damage
    (update_mobs: base_damage * (1 + 2.5 * is_sleeping)); arrows and spells are not multiplied;
  * "Enchanting: adjacent to enchantment table": the player must face it (game_logic.enchant reads the faced block);
  * "Place furnace (PLACE_FURNACE) to smelt iron": there is no smelting (the guide's own Crafting Reference), the
    furnace is for iron tools;
- our HUD's names: the light is "Light: Day / Dusk / Night" in the status lines, not in [Status]; [Equipment], not [Equip];
- Pro's landmark memory, which this env does not have: "Add a placed-station landmark ..." left out, the MAP_ADD /
  MAP_GET protocol and "what to record" left out, "Your spatial memory or scratchpad" -> "Your notes and memory";
- the seeded STRATEGY and PLAN are the last section of GUIDE_PROMPT (static: our notes are not seeded);
- the system prompt's copy of the start floor's guide drops "(Current Floor)" from its heading, since the agent may
  leave that floor during the segment; the turn notes keep it.

Checked and kept as Pro says it: the recipes and stations, PLACE_TABLE 2 wood, PLACE_FURNACE 1 stone, DO removes a table
or furnace, 8 kills open a floor's ladder and the Overworld's is open, a new floor gives XP, the attributes, potions
(+-health / mana / energy), torches 1 wood + 1 coal, one armour piece per MAKE_IRON_ARMOR, the bow in the first chest
on Floor 1, books on Floors 3 and 4, the ice table on 3 and the fire table on 4, enchant +50% / -20% per piece,
knights and archers halve physical damage, spells 2 mana, the observation glyphs (craftax glyphbench_api's Unicode
table is the one Pro's guide uses).

The floor guides go where KV eviction cannot drop them: the start floor's in the system prompt (floor_guide_section),
another floor's in a turn message after the floor change and again every env.floor_guide_every turns
(floor_note). Never the next floor's: Pro shows only the current one.
"""

from __future__ import annotations

GUIDE_PROMPT = """\
# Craftax Game Guide

## Goal
Descend through all 9 floors (0-8) and defeat the Necromancer on floor 8.

Craftax is a roguelike survival game. You control a character (shown as ←→↑↓ indicating your facing direction) on a grid map.

## Core Mechanics
- You have 5 intrinsics: HP, Food, Drink, Energy, Mana.
- Food, Drink, Energy decay over time. Replenish by eating (kill cows/eat ripe plants), drinking (face water + DO), sleeping (SLEEP restores HP when food/drink/energy > 0).
- HP recovers when food, drink AND energy are all > 0.  If HP reaches 0 you die.
- Mana recovers naturally; used for spells and enchanting.
- To interact with the block you are FACING, use DO.  You must be adjacent and facing toward it.
- To face a direction, move in that direction first (MOVE_LEFT/MOVE_RIGHT/MOVE_UP/MOVE_DOWN).  If blocked, you turn without moving.
- Your absolute position Pos:(row,col) is shown in the status bar. Use it to navigate and record locations.
- The map is 48x48 (rows 0-47, cols 0-47). Blank spaces at the edges are out of bounds — you cannot go there. Turn around!
- When eating or drinking, repeat DO until the stat is FULL. Leaving with partial food/drink is risky.

## Progression
- Mine trees (face tree + DO) to get wood. A crafting table costs 2 wood;
  collect at least 3 wood before placing it so 1 wood remains for a pickaxe.
  PLACE_TABLE puts the table on the empty tile you face. Stand adjacent to the
  visible table, then craft tools.
- Craft pickaxe to mine stone/ores.  Place furnace (PLACE_FURNACE) to craft iron tools.
- Kill 8 monsters per floor to unlock the ladder down (▼). Stand on ▼ and DESCEND.
- Each new floor awards XP to spend on Dexterity, Strength, or Intelligence.

## Attributes
- Dexterity: increases max food/drink/energy, slows decay, increases bow damage.
- Strength: increases melee damage and max HP.
- Intelligence: increases max mana, spell/enchantment damage.

## Potions
- Found in chests. 6 colours, effects randomized each game (+-health, +-mana, +-energy).
- Experiment carefully!

## Day/Night Cycle
- The overworld has a day/night cycle shown in the status lines as Light: Day, Dusk, or Night.
- At night, more hostile mobs spawn on the overworld. Be cautious or sleep through it.
- Dark cavern floors are unlit regardless of time — you need torches (PLACE_TORCH).
- Torches are crafted from 1 wood + 1 coal (MAKE_TORCH).

## Deep-floor survival discipline
- Armour protection is cumulative. Each MAKE_IRON_ARMOR action crafts exactly
  one next missing piece for 3 iron + 3 coal; one helm is only partial
  protection. Before sustained combat in the Gnomish Mines, deliberately craft
  several iron pieces (ideally all four when resources permit), rather than
  spending every ore on tools or descending with a single piece.
- Never SLEEP exposed in an open room or while a hostile or projectile lane is
  visible: sleeping multiplies incoming melee damage by 3.5. First seek a naturally
  narrow cavity, corner, or one-tile corridor. Use PLACE_STONE to close the
  remaining one or two entrances, verify that the shelter is enclosed and
  quiet, then SLEEP. If no useful natural shelter is nearby, build a compact
  four-sided stone enclosure around yourself instead. Mine an exit after
  waking if necessary.
- The Gnomish Mines are the third level (Floor 2) and are truly dark. Carry a
  reserve of torches, place one before advancing beyond the lit area, and add
  well-spaced lights at new corridors/intersections. Confirm that the torch was
  consumed and terrain became visible; explore the revealed area cautiously
  instead of walking or fighting into darkness.

## Combat Tips
- Armour significantly reduces damage taken. Iron armour helps a lot; diamond
  armour (3 diamonds per piece) is even better. Worth crafting when you can.
- Diamond sword (1 wood + 2 diamonds) deals the most melee damage in the game.
- Important: you take 3.5x melee damage while asleep. Consider blocking entry points with
  PLACE_STONE or using natural walls/corners/tunnels before sleeping.
- Craft arrows (MAKE_ARROW) for ranged combat with your bow (SHOOT_ARROW).

## Crafting Reference
Crafting is automatic — use the crafting ACTION while standing adjacent to the required
station(s) with the right materials in your inventory. There is no smelting step.
Raw ores (iron, coal, diamond, etc.) are used directly in recipes. Do not use DO on a crafting
table or furnace — that will destroy it. Only use the specific MAKE_* action keys.
- PLACE_TABLE costs 2 wood and needs an empty faced tile. PLACE_FURNACE costs 1 stone.
- Adjacent to crafting table: MAKE_WOOD_PICKAXE (1 wood), MAKE_WOOD_SWORD (1 wood)
- MAKE_STONE_PICKAXE (1 wood + 1 stone), MAKE_STONE_SWORD (1 wood + 1 stone)
- Adjacent to crafting table AND furnace: MAKE_IRON_PICKAXE (1 wood + 1 stone + 1 iron + 1 coal), MAKE_IRON_SWORD (1 wood + 1 stone + 1 iron + 1 coal)
- MAKE_DIAMOND_PICKAXE (1 wood + 3 diamonds), MAKE_DIAMOND_SWORD (1 wood + 2 diamonds)
- MAKE_IRON_ARMOR (3 iron + 3 coal per piece), MAKE_DIAMOND_ARMOR (3 diamonds per piece)
- MAKE_ARROW (1 wood + 1 stone), MAKE_TORCH (1 wood + 1 coal)
- Enchanting: facing an enchantment table, 9 mana + sapphire (ice) or ruby (fire)
- All crafting/enchanting actions work instantly if you have materials + correct adjacency.

## Action-result grounding (critical)
- An action is successful ONLY when the next observation confirms it: inventory
  is consumed/gained, [Equipment] changes, a station appears in the grid, an
  achievement unlocks, or the relevant state changes.
- Zero reward does not itself imply failure, but an unchanged HUD/grid does.
  Never mark a table/tool/furnace as placed or crafted merely because you sent
  its action. If state is unchanged, diagnose the missing material, adjacency,
  facing, or empty target and adapt immediately.


## Available Actions
Movement: MOVE_LEFT, MOVE_RIGHT, MOVE_UP, MOVE_DOWN (also turns you to face that direction)
Interact: DO (mine block / attack creature / drink water / eat plant / open chest - in your facing direction)
Rest: SLEEP (restores energy; HP recovers while asleep if food/drink/energy>0; wakes at max energy or if attacked; 3.5x melee damage while asleep)
      REST (idles until HP is full, food=0, drink=0, or attacked; normal damage)
Place: PLACE_STONE, PLACE_TABLE, PLACE_FURNACE, PLACE_PLANT, PLACE_TORCH
Craft (adjacent to table): MAKE_WOOD_PICKAXE, MAKE_STONE_PICKAXE, MAKE_IRON_PICKAXE, MAKE_DIAMOND_PICKAXE
  MAKE_WOOD_SWORD, MAKE_STONE_SWORD, MAKE_IRON_SWORD, MAKE_DIAMOND_SWORD
  MAKE_IRON_ARMOR, MAKE_DIAMOND_ARMOR, MAKE_ARROW, MAKE_TORCH
Combat: SHOOT_ARROW, CAST_FIREBALL, CAST_ICEBALL
Spells: READ_BOOK, ENCHANT_SWORD, ENCHANT_ARMOR, ENCHANT_BOW
Potions: DRINK_POTION_RED, DRINK_POTION_GREEN, DRINK_POTION_BLUE, DRINK_POTION_PINK, DRINK_POTION_CYAN, DRINK_POTION_YELLOW
Navigate: DESCEND (go down ladder ▼), ASCEND (go up ladder △)
Level up: LEVEL_UP_DEXTERITY, LEVEL_UP_STRENGTH, LEVEL_UP_INTELLIGENCE
Do nothing: NOOP

Grounding rules:
- The map view is ALWAYS the ground truth. Read it FIRST before consulting memory.
- Your notes and memory may be outdated — verify against the map.
- Use your recent-action history to detect loops. If repeating actions, change strategy.

## Starting strategy and plan (Pro's opening scratchpad)
STRATEGY: Survive, climb the tech tree (wood->stone->iron->diamond tools + armour), learn both spells, prepare ice & fire enchants, then descend floors 0->8 and defeat the Necromancer.
PLAN:
1. [ ] Collect >=3 wood; place table (2); craft wood pickaxe (1)
2. [ ] Mine coal+iron, build furnace, craft iron tools + armour
3. [ ] Keep food/drink/energy up; find the ladder and DESCEND"""


FLOOR_GUIDES: dict[int, str] = {
    0: """\
## Floor 0: Overworld (Current Floor)
Grasslands, lakes and mountains.  Trees (♣) give wood, stone (S) needs a pickaxe.
- PRIORITY: collect at least 3 wood -> place crafting table (2 wood) -> craft wood pickaxe (1 wood) -> mine stone -> craft stone tools -> mine coal/iron -> craft iron tools + iron armour.
- Progress promptly: once you have a stone pickaxe, stone sword, >=4 spare
  wood, and safe food/drink/energy, locating the open ladder and descending is
  the main objective. Do not overfarm common stone, but keep collecting useful
  coal and iron: tools consume some of each and multiple armour pieces are a
  key safety investment before sustained combat on floor 2. Floor 2 is richer
  in ore, so it is reasonable to finish the set from a lit base there.
- Eat cows (c) for food, drink from water (≈), sleep when energy is low.
- Collect saplings from grass (DO on grass) and plant them (PLACE_PLANT) for future food.
- Collect wood before descending - it's scarce underground.
- Find the ladder down (▼) and DESCEND when ready.
- The overworld ladder is always open (no kill requirement).""",
    1: """\
## Floor 1: Dungeon (Current Floor)
Connected rooms with paths.  Contains fountains (⊙) and chests ($).
- First chest gives a bow.  Craft arrows (MAKE_ARROW) at a crafting table.
- Kill 8 orcs/mages to unlock the ladder down (▼).
- Snails (s) can be eaten for food.
- Drink from fountains (⊙) by facing them + DO.
- If low HP or energy: move into a narrow room/corridor, seal its one or two
  approaches with stone, verify no hostile has access, then SLEEP or REST.
- Before descending, check armour and torch reserves. A single iron piece is
  weak preparation for sustained combat on the darker, more dangerous floor 2.""",
    2: """\
## Floor 2: Gnomish Mines (Current Floor)
Dark cavern - you MUST place torches (PLACE_TORCH) to see. Craft torches from wood + coal.
- Establish a lit, defensible foothold near the ladder before ranging outward.
  Place lights ahead at useful spacing, inspect each newly revealed area, and
  avoid pushing into darkness while injured or pursued.
- Rich in ores: coal, iron, diamonds, sapphires, rubies along cavern edges.
- Bats (b) can be eaten.  Pools of water (≈) for drinking.
- Gnomes are stronger than orcs - avoid being surrounded in open spaces.
- PRIORITY: craft diamond sword (1 wood + 2 diamonds) for massive damage, then diamond pickaxe (1 wood + 3 diamonds) to mine sapphires/rubies.
- Craft iron armour repeatedly (3 iron + 3 coal per piece) or diamond armour
  (3 diamonds per piece). One action makes only one armour piece; aim for
  several pieces before sustained gnome combat. Mine from the lit foothold and
  return to a table + furnace as resources accumulate.""",
    3: """\
## Floor 3: Sewers (Current Floor)
Dungeon layout with water patches.  Fill water gaps by placing stone then mining it.
- Lizards swim through water - very dangerous!  Kobolds throw high-damage daggers.
- First chest contains a BOOK - read it (READ_BOOK) to learn fireball or iceball spell.
- Spells cost 2 mana (CAST_FIREBALL / CAST_ICEBALL).  They do fire/ice damage.
- Later enemies resist physical damage - spells become essential!
- ICE enchantment table (Ⓔ) is on this floor.  Enchant items with sapphires (9 mana + sapphire).
- Enchanting sword/bow: +50% ice damage.  Enchanting armour: -20% ice damage per piece.""",
    4: """\
## Floor 4: Vaults (Current Floor)
Another dungeon level.  Contains a second book and the FIRE enchantment table (Ⓔ).
- Knights and archers are armoured - physical damage is HALVED against them.
- Use enchanted weapons or spells (fire/ice) to deal effective damage.
- Enchant with rubies at the fire enchantment table (9 mana + ruby).""",
    5: """\
## Floor 5: Troll Mines (Current Floor)
Dark cavern, richest in ores.  Place torches to see.
- PRIORITY: Mine everything - craft full diamond armour if possible.
- Trolls are very strong.  Deep things in water are weak but have deadly ranged attacks.
- Rich in coal, iron, diamonds, sapphires, rubies.""",
    6: """\
## Floor 6: Fire Realm (Current Floor)
Islands separated by lava (♨).  No water on this level!
- Build bridges: PLACE_STONE on lava, then mine the stone to create a path.
- Pigmen and fire elementals are immune to fire damage and resist physical.
- ICE damage is required (ice spells or ice-enchanted weapons).
- Periodically ASCEND to Troll Mines to drink water.
- Lots of coal and rubies available.""",
    7: """\
## Floor 7: Ice Realm (Current Floor)
Dark level - place torches.  Frost trolls and ice elementals are the strongest creatures.
- They are immune to ice damage - FIRE damage required.
- No food on this level - ASCEND to Fire Realm to eat.
- Lots of sapphires and rubies in the mountains.
- This is the last floor before the boss!""",
    8: """\
## Floor 8: Graveyard - BOSS LEVEL (Current Floor)
The necromancer (N) is the final boss.  No ladder out.  No food/water, but intrinsics don't decay.
- The necromancer summons waves of enemies from graves (⚰).
- Kill all enemies in a wave -> necromancer becomes VULNERABLE (N turns yellow).
- Attack the vulnerable necromancer (face + DO) to trigger the next wave.
- Waves correspond to creatures from each floor (floor 0 through floor 7).
- After defeating the final wave (ice realm), attack the necromancer to WIN!""",
}


def floor_guide_section(floor: int) -> str:
    """The system prompt's FLOOR GUIDE: the floor the segment starts on (Pro's [Focus], never the next floor)."""
    if floor not in FLOOR_GUIDES:
        return ""
    return "FLOOR GUIDE (the floor you start this segment on)\n" + FLOOR_GUIDES[floor].replace(" (Current Floor)", "", 1)


def floor_note(floor: int) -> str:
    """A turn message's floor guide, while the agent is on a floor the system prompt's FLOOR GUIDE does not cover:
    after a floor change, and again every env.floor_guide_every turns so one copy is always inside the eviction
    window (Pro shows the current floor's guide on every turn)."""
    return f"[Floor guide]\n{FLOOR_GUIDES[floor]}" if floor in FLOOR_GUIDES else ""
