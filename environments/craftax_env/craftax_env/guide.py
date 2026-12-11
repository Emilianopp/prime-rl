"""The GlyphBench Pro game guide, adapted to this env (env.guide, env.floor_guide).

GlyphBench's Pro / Guided Memory harness (VmaxAI/glyphbench, src/glyphbench/pro_harness/) gives the model, on top
of the basic game prompt: guides_craftax.GENERAL_GUIDE + ACTION_SPACE_TEXT in its system prompt, the current
floor's FLOOR_GUIDES entry as the [Focus] of every action turn, and a scratchpad seeded with a STRATEGY and a
3-step PLAN (adapters.CraftaxAdapter.initial_scratchpad). This module carries the same information at Pro's
level, wording kept where it is right:

- the seeded STRATEGY and PLAN are the Goal section's "Overall strategy" and "A starting plan" lines (static: our
  notes are not seeded);
- our action names (MOVE_LEFT, MAKE_IRON_ARMOR, ENCHANT_ARMOR, LEVEL_UP_*); none of Pro's memory protocol (landmark
  MAP_ADD / MAP_GET commands, "what to record"): our memory is the notes, the world memory and KNOWN PLACES;
- corrected where Pro is wrong or vague, from the craftax package: a sleeping player takes 3.5 times the melee
  damage, not 2.5 (update_mobs: ``base_damage * (1 + 2.5 * is_sleeping)``); potions are +8 or -3 of HP, mana or
  energy (drink_potion); food from an animal comes only when it dies (util.attack_mob: +6 food on the kill);
  only floors below the Overworld give XP on the first visit (change_floor); the table and the furnace must each be
  within one step of the player (do_crafting.is_near_block);
- a few facts Pro's own advice depends on: which pickaxe each ore needs, how many arrows and torches one craft
  gives (2, 4), and that DO on a table or furnace removes it and gives nothing back (do_action: the block becomes
  PATH).

The floor guides go where KV eviction cannot drop them: the start floor's in the system prompt (floor_guide_section),
another floor's in a turn message after the floor change and again every env.floor_guide_every turns
(floor_note). Never the next floor's: Pro shows only the current one.

Where each fact comes from (all in the installed craftax package):
  recipes, stations, amounts ............ game_logic.do_crafting, place_block (table 2 wood, furnace 1 stone)
  ore pickaxe levels ..................... game_logic.do_action (iron >= 2, diamond >= 3, sapphire / ruby >= 4)
  armour, enchant defence ................ util/game_logic_utils.get_damage_done_to_player (F3 guide's -20% per piece)
  mob immunities, knights halve physical . constants.MOB_TYPE_DEFENSE_MAPPING
  sleep / rest / recovery / decay ........ game_logic.update_player_intrinsics, update_mobs (sleep x3.5 melee)
  enchanting ............................. game_logic.enchant (9 mana, 1 ruby at fire / sapphire at ice table)
  spells ................................. game_logic.cast_spell (2 mana, needs the spell learned), read_book
  books, bow ............................. game_logic.add_items_from_chest (bow: first chest on F1; book: first on F3, F4)
  XP, level-ups .......................... game_logic.change_floor (+1 XP on a lower floor's first visit), level_up_attributes
  food from animals ...................... util/game_logic_utils.attack_mob (+6 food on the kill), eat plant +4
  ladder ................................. 8 kills on a floor (MONSTERS_KILLED_TO_CLEAR_LEVEL), F0's is always open
  floors and tables ...................... world_gen_configs (ice table F3 Sewers, fire table F4 Vaults)
"""

from __future__ import annotations

GUIDE_PROMPT = """\
GAME GUIDE (how Craftax works, and advice on playing it)

Goal
- Descend through all 9 floors (0-8) and defeat the Necromancer on floor 8.
- Overall strategy: survive, climb the tech tree (wood -> stone -> iron -> diamond tools + armour), learn both \
spells, prepare ice and fire enchants, then descend floors 0 -> 8 and defeat the Necromancer.
- A starting plan: 1. collect at least 3 wood, place a table (2 wood), craft a wood pickaxe (1 wood); 2. mine coal \
and iron, build a furnace, craft iron tools + armour; 3. keep food, drink and energy up, find the ladder and DESCEND.

Core mechanics
- You have 5 intrinsics: HP, Food, Drink, Energy, Mana. Food, Drink and Energy fall over time. Food: kill a cow \
(several DO; snails and bats below) or eat a ripe plant (DO). Drink: DO facing water or a fountain. Energy: SLEEP.
- HP recovers when food, drink AND energy are all above 0. If HP reaches 0 you die.
- Mana recovers naturally; it is used for spells and enchanting.
- DO acts on the cell you are FACING: you must be next to it and facing it. To face a direction, move in that \
direction; if blocked, you turn without moving.
- Your position Pos: (row,col) is in the status lines. The map is 48x48 (rows 0-47, cols 0-47); you cannot leave it.
- When drinking, repeat DO until Drink is full; eat until Food is full. Leaving with partial food or drink is risky.

Progression
- Chop trees (DO facing a tree) for wood. A crafting table (PLACE_TABLE) costs 2 wood: collect at least 3 wood \
first so 1 is left for a pickaxe. PLACE_TABLE puts the table on the free cell you face. Stand next to it, then \
craft.
- A pickaxe lets you mine: stone and coal need a wood pickaxe, iron a stone pickaxe, diamond an iron pickaxe, \
sapphire and ruby a diamond pickaxe. Iron tools and iron armour need a furnace (PLACE_FURNACE, 1 stone) as well as \
the table, both within one step of you.
- Every floor below the Overworld opens its down-ladder (▼) after 8 kills on that floor; the Overworld's is always \
open. Stand on ▼ and DESCEND.
- The first visit to each floor below the Overworld gives XP to spend on Dexterity, Strength or Intelligence \
(LEVEL_UP_DEXTERITY, LEVEL_UP_STRENGTH, LEVEL_UP_INTELLIGENCE).

Attributes
- Dexterity: increases max food, drink and energy, slows their decay, increases bow damage.
- Strength: increases melee damage and max HP.
- Intelligence: increases max mana and spell and enchantment damage.

Crafting reference (crafting is instant: with the materials, stand within one step of the station(s), the 8 cells \
around you, and use the MAKE_ action; there is no smelting step, ores are used as they are)
- Next to a crafting table: MAKE_WOOD_PICKAXE (1 wood), MAKE_WOOD_SWORD (1 wood), MAKE_STONE_PICKAXE (1 wood + 1 \
stone), MAKE_STONE_SWORD (1 wood + 1 stone).
- Next to a crafting table AND a furnace: MAKE_IRON_PICKAXE (1 wood + 1 stone + 1 iron + 1 coal), MAKE_IRON_SWORD \
(1 wood + 1 stone + 1 iron + 1 coal), MAKE_IRON_ARMOR (3 iron + 3 coal per piece).
- Next to a crafting table: MAKE_DIAMOND_PICKAXE (1 wood + 3 diamonds), MAKE_DIAMOND_SWORD (1 wood + 2 diamonds), \
MAKE_DIAMOND_ARMOR (3 diamonds per piece).
- Next to a crafting table: MAKE_ARROW (1 wood + 1 stone, gives 2 arrows), MAKE_TORCH (1 wood + 1 coal, gives 4 \
torches).
- Enchanting: face an enchantment table (Ⓔ) with 9 mana and a sapphire (ice) or a ruby (fire), then \
ENCHANT_SWORD, ENCHANT_ARMOR or ENCHANT_BOW.
- Do not use DO on a crafting table or furnace: that removes it and gives nothing back. Use only the MAKE_ actions.

Potions
- Found in chests. 6 colours; each colour's effect is random per game: +8 or -3 of HP, mana or energy. \
Experiment carefully!

Day and night
- The Overworld has a day/night cycle (Day, Dusk, Night in the status). At night more hostile mobs spawn on the \
Overworld: be careful or sleep through it.
- Dark cavern floors are unlit whatever the time: you need torches (MAKE_TORCH) and PLACE_TORCH.

Deep-floor survival discipline
- Armour protection is cumulative. Each MAKE_IRON_ARMOR crafts exactly one next missing piece for 3 iron + 3 coal; \
one piece is only partial protection. Before sustained combat in the Gnomish Mines (Floor 2), deliberately craft \
several iron pieces (ideally all four when resources permit), rather than spending every ore on tools or \
descending with a single piece.
- Never SLEEP exposed in an open room or while a hostile or projectile lane is visible: while asleep, melee hits do \
3.5 times the damage. First find a narrow cavity, corner or one-cell corridor, use PLACE_STONE to close the \
remaining one or two entrances, check that the shelter is closed and quiet, then SLEEP. If there is no natural \
shelter near, build a small four-sided stone enclosure around yourself. Mine an exit after waking.
- The Gnomish Mines (Floor 2) are truly dark. Carry a reserve of torches, place one before going past the lit \
area, and add well-spaced lights at new corridors and crossings. Check that the torch was used and the ground \
became visible; explore what it reveals with care instead of walking or fighting into darkness.

Combat tips
- Armour significantly reduces damage taken. Iron armour helps a lot; diamond armour (3 diamonds per piece) is \
even better. Worth crafting when you can.
- A diamond sword (1 wood + 2 diamonds) deals the most melee damage in the game.
- Craft arrows (MAKE_ARROW) for ranged combat with a bow (SHOOT_ARROW).

Actions that need explaining
- SLEEP restores energy; HP recovers while asleep if food, drink and energy are above 0; you wake at full energy or \
when attacked; melee hits do 3.5 times the damage while you sleep.
- REST waits in place until HP is full, food or drink is 0, or you are attacked; damage is normal.

Action results
- An action worked ONLY when the next observation shows it: inventory used or gained, equipment changed, a station \
appears in the grid, an achievement unlocks. If nothing changed, find what was missing (material, station, \
facing, a free cell) and adapt at once.
- The observation is always the truth; your notes and memory may be out of date. If an action keeps failing or you \
are going back and forth, change approach."""


FLOOR_GUIDES: dict[int, str] = {
    0: """\
Floor 0: Overworld
Grasslands, lakes and mountains. Trees give wood; stone needs a pickaxe.
- PRIORITY: collect at least 3 wood -> place a crafting table (2 wood) -> craft a wood pickaxe (1 wood) -> mine \
stone -> craft stone tools -> mine coal and iron -> craft iron tools and iron armour.
- Progress promptly: once you have a stone pickaxe, a stone sword, 4 or more spare wood, and safe food, drink and \
energy, finding the ladder and descending is the main objective. Do not overfarm common stone, but keep collecting \
coal and iron: tools use some of each, and several armour pieces are a key safety investment before sustained \
combat on Floor 2. Floor 2 is richer in ore, so it is reasonable to finish the set from a lit base there.
- Eat cows for food, drink from water, sleep when energy is low.
- Collect saplings from grass (DO on grass) and plant them (PLACE_PLANT) for later food.
- Collect wood before descending: it is scarce underground.
- Find the ladder down (▼) and DESCEND when ready. The Overworld ladder is always open (no kills needed).""",
    1: """\
Floor 1: Dungeon
Connected rooms and corridors, with fountains and chests.
- The first chest you open on this floor gives a bow. Craft arrows (MAKE_ARROW) at a crafting table.
- Kill 8 monsters (orc soldiers, orc mages) to open the ladder down (▼).
- Snails can be eaten for food. Drink from fountains by facing one and using DO.
- If health or energy is low: go into a narrow room or corridor, seal its one or two approaches with stone, check \
that no hostile can reach you, then SLEEP or REST.
- Before descending, check your armour and torches. A single iron piece is weak preparation for sustained combat \
on the darker, more dangerous Floor 2.""",
    2: """\
Floor 2: Gnomish Mines
A dark cavern: you MUST place torches (PLACE_TORCH) to see. Torches are made from wood + coal.
- Set up a lit, defensible foothold near the ladder before going further. Place lights ahead at useful spacing, \
look over each newly lit area, and do not push into darkness while hurt or chased.
- Rich in ore: coal, iron, diamonds, sapphires and rubies along the cavern edges.
- Bats can be eaten. Pools of water to drink from.
- Gnomes are stronger than orcs: avoid being surrounded in open spaces.
- PRIORITY: craft a diamond sword (1 wood + 2 diamonds) for much more damage, then a diamond pickaxe (1 wood + 3 \
diamonds) to mine sapphires and rubies.
- Craft iron armour repeatedly (3 iron + 3 coal per piece) or diamond armour (3 diamonds per piece). One action \
makes only one piece: aim for several pieces before sustained fighting with gnomes. Mine from the lit foothold and \
go back to a table and furnace as resources build up.""",
    3: """\
Floor 3: Sewers
Rooms with water patches. Cross water by placing stone on it (PLACE_STONE), then mining the stone.
- Lizards swim through water: very dangerous! Kobolds throw high-damage daggers.
- The first chest on this floor contains a BOOK: read it (READ_BOOK) to learn fireball or iceball.
- Spells cost 2 mana (CAST_FIREBALL / CAST_ICEBALL) and do fire or ice damage.
- Later enemies resist physical damage: spells and enchanted weapons become essential.
- The ICE enchantment table (Ⓔ) is on this floor. Enchant with sapphires (9 mana + 1 sapphire).
- An enchanted sword or bow adds 50% ice damage. Enchanted armour takes 20% off ice damage per piece.""",
    4: """\
Floor 4: Vaults
Another dungeon floor. It holds a second book (in the first chest) and the FIRE enchantment table (Ⓔ).
- Knights and archers are armoured: physical damage against them is HALVED.
- Use enchanted weapons or spells (fire or ice) for effective damage.
- Enchant with rubies at the fire enchantment table (9 mana + 1 ruby).""",
    5: """\
Floor 5: Troll Mines
A dark cavern, the richest in ore. Place torches to see.
- PRIORITY: mine everything; craft full diamond armour if you can.
- Trolls are very strong. Deep things in the water are weak but have deadly ranged attacks.
- Rich in coal, iron, diamonds, sapphires and rubies.""",
    6: """\
Floor 6: Fire Realm
Islands separated by lava. No water on this floor!
- Build bridges: PLACE_STONE on lava, then mine the stone to make a path.
- Pigmen and fire elementals are immune to fire damage and resist physical damage.
- ICE damage is required (iceball, or ice-enchanted weapons).
- ASCEND to the Troll Mines from time to time to drink.
- Lots of coal and rubies.""",
    7: """\
Floor 7: Ice Realm
A dark floor: place torches. Frost trolls and ice elementals are the strongest creatures.
- They are immune to ice damage: FIRE damage is required.
- No food on this floor: ASCEND to the Fire Realm to eat.
- Lots of sapphires and rubies in the mountains.
- This is the last floor before the boss!""",
    8: """\
Floor 8: Graveyard (boss)
The Necromancer is the final boss. No ladder out. No food or water, but food, drink and energy do not fall.
- The Necromancer summons waves of enemies from graves.
- Kill every enemy in a wave: the Necromancer becomes VULNERABLE.
- Attack the vulnerable Necromancer (face it + DO) to start the next wave.
- The waves bring creatures from each floor (Floor 0 to Floor 7).
- After the last wave, attack the Necromancer to WIN!""",
}


def floor_guide_section(floor: int) -> str:
    """The system prompt's FLOOR GUIDE: the floor the segment starts on (Pro's [Focus], never the next floor)."""
    return f"FLOOR GUIDE (the floor you start this segment on)\n\n{FLOOR_GUIDES[floor]}" if floor in FLOOR_GUIDES else ""


def floor_note(floor: int) -> str:
    """A turn message's floor guide, while the agent is on a floor the system prompt's FLOOR GUIDE does not cover:
    after a floor change, and again every env.floor_guide_every turns so one copy is always inside the eviction
    window (Pro shows the current floor's guide on every turn)."""
    return f"[Floor guide] You are on Floor {floor}.\n\n{FLOOR_GUIDES[floor]}" if floor in FLOOR_GUIDES else ""
