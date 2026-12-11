"""The GlyphBench Pro game guide, adapted to this env (env.guide, env.floor_guide).

GlyphBench's Pro / Guided Memory harness (VmaxAI/glyphbench, src/glyphbench/pro_harness/guides_craftax.py) gives
the model a hand-written guide on top of the basic game prompt: ``GENERAL_GUIDE`` + ``ACTION_SPACE_TEXT`` in its
system prompt, and ``FLOOR_GUIDES[floor]`` as the [Focus] of every action turn. This module carries the same
information at the same level (recipes and costs, attributes, potions, enchanting, its strategy advice and its
per-floor guides), with these changes:

- our action names (MOVE_LEFT, MAKE_IRON_ARMOR, ENCHANT_ARMOR, ...), and none of its memory protocol (landmark
  MAP_ADD / MAP_GET commands, "what to record"): our memory is the notes, the world memory and KNOWN PLACES;
- facts checked in craftax/craftax/game_logic.py, constants.py and util/game_logic_utils.py, three corrected:
  * sleeping: melee hits do 3.5 times the damage, not 2.5 (update_mobs: ``base_damage * (1 + 2.5 * is_sleeping)``);
    arrows and spells are not multiplied;
  * armour: a piece takes off 10% of physical damage if iron and 20% if diamond (get_damage_done_to_player:
    ``armour * 0.1`` per slot, iron is level 1, diamond level 2); Pro implies the same for both;
  * potions: +8 or -3 of health, mana or energy (drink_potion), Pro says only "+-";
- details Pro leaves out but its own text depends on: what each attribute does by how much (game_logic:
  update_player_intrinsics, get_player_damage_vector, the projectile scaling), how much MAKE_ARROW and MAKE_TORCH
  give (2 arrows, 4 torches), which pickaxe each ore needs, and that DO on a table or furnace removes it and gives
  nothing back (game_logic.do_action: the block becomes PATH).

Where each fact comes from (all in the installed craftax package):
  recipes, stations, amounts ............ game_logic.do_crafting, place_block (table 2 wood, furnace 1 stone)
  ore pickaxe levels ..................... game_logic.do_action (iron >= 2, diamond >= 3, sapphire / ruby >= 4)
  damage, armour, enchant defence ........ util/game_logic_utils.get_damage_done_to_player, get_player_damage_vector
  mob damage / health / defence .......... constants.MOB_TYPE_DAMAGE_MAPPING, _HEALTH_MAPPING, _DEFENSE_MAPPING
  sleep / rest / recovery / decay ........ game_logic.update_player_intrinsics, update_mobs (sleep x3.5 melee)
  enchanting ............................. game_logic.enchant (9 mana, 1 ruby at fire / sapphire at ice table)
  spells ................................. game_logic.cast_spell (2 mana, needs the spell learned), read_book
  books, bow ............................. game_logic.add_items_from_chest (bow: first chest on F1; book: first on F3, F4)
  XP, level-ups .......................... game_logic.change_floor (+1 XP on a floor's first visit), level_up_attributes
                                           (needs 1 XP, attribute max 5)
  ladder ................................. 8 kills on a floor (MONSTERS_KILLED_TO_CLEAR_LEVEL), F0's is always open
  floors and tables ...................... world_gen_configs (ice table F3 Sewers, fire table F4 Vaults)
"""

from __future__ import annotations

GUIDE_PROMPT = """\
GAME GUIDE (how Craftax works, and advice on playing it)

Goal
- Descend through all 9 floors (0-8) and defeat the Necromancer on floor 8. Each floor's first visit, each new \
mob kind killed and each new item made is an achievement.

Core mechanics
- You have 5 intrinsics: Health, Food, Drink, Energy, Mana. Food, Drink and Energy fall over time. Eat (DO facing a \
cow, snail, bat or ripe plant), drink (DO facing water or a fountain), SLEEP for energy. Health grows back only \
while food, drink and energy are all above 0; at 0 health you die.
- Mana grows back by itself; spells and enchanting use it.
- DO acts on the cell you face: you must stand next to it and face it. Moving toward a blocked cell turns you to \
face it without moving.
- Your position Pos: (row,col) is in the status lines. The map is 48x48 (rows 0-47, cols 0-47); you cannot leave it.
- When eating or drinking, repeat DO until the stat is full: leaving with partial food or drink is risky.

Progression
- Chop trees (DO facing a tree) for wood. A crafting table (PLACE_TABLE) costs 2 wood: collect at least 3 wood \
first so 1 is left for a pickaxe. PLACE_TABLE puts the table on the free cell you face. Stand next to it, then \
craft.
- A pickaxe lets you mine: stone and coal need a wood pickaxe, iron a stone pickaxe, diamond an iron pickaxe, \
sapphire and ruby a diamond pickaxe. A furnace (PLACE_FURNACE, 1 stone) next to the table is needed for iron tools \
and iron armour.
- Every floor below the Overworld opens its down-ladder (▼) after 8 kills on that floor; the Overworld's is always \
open. Stand on ▼ and DESCEND.
- The first visit to each floor gives 1 XP to spend on Dexterity, Strength or Intelligence (LEVEL_UP_*; each \
attribute goes up to 5).

Attributes (each level above 1)
- Dexterity: +2 max food, drink and energy; food, drink and energy fall 12.5% slower; arrows do 20% more damage.
- Strength: +1 max health; melee does 25% more damage.
- Intelligence: +3 max mana; mana grows back 25% faster; spells do 50% more damage.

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
- Enchanting: face an enchantment table (Ⓔ) with 9 mana and 1 sapphire (ice table) or 1 ruby (fire table), then \
ENCHANT_SWORD, ENCHANT_ARMOR or ENCHANT_BOW.
- Do not use DO on a crafting table or furnace: that removes it and gives nothing back. Use only the MAKE_ actions.

Combat and armour
- Your hit does 1 bare-handed, 2 with a wood sword, 3 stone, 5 iron, 8 diamond. A diamond sword deals the most \
melee damage in the game. An enchanted sword or bow adds half again as fire or ice damage.
- Armour protection is cumulative. Each MAKE_IRON_ARMOR crafts exactly one next missing piece (4 pieces in all); \
each iron piece takes 10% off physical damage, each diamond piece 20%. One piece is only partial protection. \
Armour enchanted at a table takes 20% off that element's damage per piece.
- Craft arrows (MAKE_ARROW) for ranged combat with a bow (SHOOT_ARROW, in the direction you face).
- READ_BOOK learns fireball or iceball; CAST_FIREBALL / CAST_ICEBALL cost 2 mana and hit in the direction you face.

Potions
- Found in chests. 6 colours; each colour's effect is random per game: +8 or -3 of health, mana or energy. \
Experiment carefully!

Day and night
- The Overworld has a day/night cycle (Day, Dusk, Night in the status). At night more hostile mobs spawn on the \
Overworld: be careful or sleep through it, walled in.
- Dark floors are unlit whatever the time: you need torches (MAKE_TORCH) and PLACE_TORCH to see.

Deep-floor survival discipline
- Before sustained combat in the Gnomish Mines (Floor 2), deliberately craft several iron armour pieces (ideally \
all four when resources permit), rather than spending every ore on tools or descending with a single piece.
- SLEEP restores energy (and health, while food and drink last) and wakes you at full energy or when hit. While \
asleep, melee hits do 3.5 times the damage. Never SLEEP exposed in an open room or while a hostile or projectile \
lane is visible. First find a narrow cavity, corner or one-cell corridor, use PLACE_STONE to close the remaining \
one or two entrances, check that the shelter is closed and quiet, then SLEEP. If there is no natural shelter near, \
build a small four-sided stone enclosure around yourself. Mine an exit after waking.
- REST waits in place until health is full, food or drink reaches 0, or you are attacked; damage is normal while \
resting.
- The Gnomish Mines (Floor 2) are truly dark. Carry a reserve of torches, place one before going past the lit \
area, and add well-spaced lights at new corridors and crossings. Check that the torch was used and the ground \
became visible; explore what it reveals with care instead of walking or fighting into darkness.

Action results
- An action worked ONLY when the next observation shows it: inventory used or gained, equipment changed, a station \
appears in the grid, an achievement unlocks. If nothing changed, find what was missing (material, station, \
facing, a free cell) and adapt at once instead of repeating it.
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
- Gnome warriors hit harder than orcs: avoid being surrounded in open spaces.
- PRIORITY: craft a diamond sword (1 wood + 2 diamonds) for much more damage, then a diamond pickaxe (1 wood + 3 \
diamonds) to mine sapphires and rubies.
- Craft iron armour repeatedly (3 iron + 3 coal per piece) or diamond armour (3 diamonds per piece). One action \
makes only one piece: aim for several pieces before sustained fighting with gnomes. Mine from the lit foothold and \
go back to a table and furnace as resources build up.""",
    3: """\
Floor 3: Sewers
Rooms with water patches. Cross water by placing stone on it (PLACE_STONE), then mining the stone.
- Lizards move through water and hit hard. Kobolds throw daggers that do heavy damage.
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
- Pigmen and fire elementals are immune to fire damage and resist physical damage almost completely.
- ICE damage is required (iceball, or ice-enchanted weapons).
- ASCEND to the Troll Mines from time to time to drink.
- Lots of coal and rubies.""",
    7: """\
Floor 7: Ice Realm
A dark floor: place torches. Frost trolls and ice elementals are the strongest creatures.
- They are immune to ice damage and resist physical damage almost completely: FIRE damage is required.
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
    """The system prompt's FLOOR GUIDE: the floor the segment starts on and the floor below it."""
    shown = [f for f in (floor, floor + 1) if f in FLOOR_GUIDES]
    head = f"FLOOR GUIDE (you start this segment on Floor {floor}"
    head += f"; Floor {floor + 1}'s guide follows, for when you go down)" if len(shown) > 1 else ")"
    return head + "\n\n" + "\n\n".join(FLOOR_GUIDES[f] for f in shown)


def floor_change_note(floor: int, in_system: bool) -> str:
    """The message after a floor change: the new floor's guide, or a pointer to the copy in the system prompt."""
    if floor not in FLOOR_GUIDES:
        return ""
    if in_system:
        return f"[Floor guide] You are now on Floor {floor}: its guide is in the FLOOR GUIDE of the system prompt.\n\n" \
               + FLOOR_GUIDES[floor]
    return f"[Floor guide] You are now on Floor {floor}.\n\n" + FLOOR_GUIDES[floor]
