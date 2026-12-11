#!/usr/bin/env python3
"""
100-Prompt Stratified Benchmark for Evaluating Spatial DiT Acceleration (RALU vs. Semantic-RALU).

Composition (N = 100, deterministic seeds):
  - 30 Portrait / Face prompts (explicitly pairing human faces with high-edge textured backgrounds
    like pine forests, brick walls, city lights, bookshelves — the exact failure regime of edge-only Canny!)
  - 30 Typography / Text-in-Image prompts (with exact ground-truth `target_text` strings for OCR CER)
  - 20 Fine-Detail Object prompts (macro textures, glass, fur, reflections)
  - 20 Complex Multi-Object Scene prompts (architecture, landscapes, vehicles)
"""
import json
import os

PORTRAITS_30 = [
    ("p01", "editorial studio portrait of a young Indian woman in vibrant embroidered silk saree against an ornate carved stone temple wall, soft golden hour light, sharp eyes"),
    ("p02", "close-up portrait of a weathered elderly fisherman wearing a knit beanie in front of tangled fishing nets and weathered wooden docks, natural overcast light"),
    ("p03", "candid portrait of a smiling barista holding a latte cup in a busy brick-wall coffee shop with chalkboard menus and hanging Edison bulbs behind"),
    ("p04", "portrait of a female violinist in a concert hall with intricate gilded balconies and wooden paneling in the background, warm spotlight on her face"),
    ("p05", "street portrait of a skateboarder standing in front of a dense graffiti-covered alley wall in Tokyo at dusk, shallow depth of field"),
    ("p06", "portrait of a botanist examining a fern inside a lush glass greenhouse packed with dense tropical foliage and iron latticework"),
    ("p07", "cinematic portrait of a medieval blacksmith standing near glowing embers with racks of iron tools and stone masonry behind"),
    ("p08", "portrait of a joyful young girl holding a sunflower in a dense field of tall sunflowers under afternoon sun"),
    ("p09", "editorial fashion portrait of a man in a tweed jacket standing in front of floor-to-ceiling antique library bookshelves"),
    ("p10", "portrait of a ceramic artist with clay on her hands in a cluttered pottery workshop filled with shelves of bowls and vases"),
    ("p11", "close-up portrait of an astronaut inside a detailed spacecraft cockpit with illuminated instrument panels and switches behind"),
    ("p12", "portrait of an elderly Japanese calligrapher seated in front of intricate shoji lattice screens and hanging ink scrolls"),
    ("p13", "outdoor portrait of a hiker in a red parka standing in a dense misty pine forest with sharp conifer needles everywhere"),
    ("p14", "portrait of a jazz saxophonist performing in a dimly lit brick jazz club with neon reflections and crowd bokeh"),
    ("p15", "portrait of a chef plating a dish in a bustling stainless-steel restaurant kitchen with hanging copper pots behind"),
    ("p16", "environmental portrait of a watchmaker wearing a loupe at a workbench covered in tiny gears and precision tools"),
    ("p17", "portrait of a ballet dancer resting near tall arched studio windows overlooking intricate Parisian wrought-iron balconies"),
    ("p18", "portrait of a surfer standing on a rocky shoreline with crashing white sea spray and jagged coastal cliffs behind"),
    ("p19", "portrait of a firefighter in turnout gear standing in front of a detailed red fire truck with chrome grilles and gauges"),
    ("p20", "close-up portrait of a young woman wearing round glasses in a rainy city street with sharp reflections and streetlights"),
    ("p21", "portrait of a mountain biker paused on a forested trail surrounded by dense ferns, tree bark, and dappled sunlight"),
    ("p22", "portrait of a classical painter holding a palette in front of an easel and walls hung with framed oil paintings"),
    ("p23", "portrait of a young Black architect holding rolled blueprints in front of a modern steel-and-glass grid skyscraper"),
    ("p24", "portrait of an Arctic researcher in a fur-trimmed hood with jagged ice ridges and blowing snow behind"),
    ("p25", "portrait of a florist arranging roses in a narrow European cobblestone market stall bursting with flowers"),
    ("p26", "portrait of a smiling grandmother knitting in a cozy cabin with patterned quilts, wood grain walls, and firewood"),
    ("p27", "portrait of a street musician playing acoustic guitar in front of an ornate wrought-iron metro entrance in Paris"),
    ("p28", "portrait of a marine biologist on a research vessel deck with ropes, radar masts, and choppy ocean waves behind"),
    ("p29", "portrait of a twin brother and sister laughing together in front of a dense autumn maple forest with crisp fallen leaves"),
    ("p30", "dramatic noir portrait of a detective in a trench coat standing beneath venetian blind shadows and rain-streaked glass"),
]

TYPOGRAPHY_30 = [
    ("t01", 'a glowing neon sign reading "OPEN" hanging on a wet dark brick alleyway at night, rain reflections on cobblestones', "OPEN"),
    ("t02", 'a ceramic coffee mug on a rustic oak table with bold hand-painted lettering reading "MORNING" facing the camera', "MORNING"),
    ("t03", 'a vintage red storefront awning in Paris with crisp white gold-trimmed text reading "BAKERY" above a window display', "BAKERY"),
    ("t04", 'a minimalist hardcover book lying on a marble desk with clean serif typography on the cover reading "SILENCE"', "SILENCE"),
    ("t05", 'a weathered yellow metal highway warning sign beside a desert road reading "SLOW" under clear blue sky', "SLOW"),
    ("t06", 'a chalkboard menu easel standing outside a cafe with neat white chalk letters reading "COFFEE" surrounded by leaf doodles', "COFFEE"),
    ("t07", 'a glowing cinema marquee at twilight with bold black illuminated letters reading "CINEMA" over a busy street', "CINEMA"),
    ("t08", 'a wooden trailhead signpost in a dense pine forest with carved white letters reading "SUMMIT"', "SUMMIT"),
    ("t09", 'a vintage vinyl record sleeve leaning against a brick wall with bold retro typography reading "JAZZ"', "JAZZ"),
    ("t10", 'a bright red London-style storefront sign with crisp white uppercase text reading "BOOKS" above crowded shelves', "BOOKS"),
    ("t11", 'a clean modern airport terminal directional sign illuminated from within reading "GATE 7" with minimalist arrow icon', "GATE 7"),
    ("t12", 'a rustic wooden barn door with painted white stencil letters reading "FARM" surrounded by climbing ivy', "FARM"),
    ("t13", 'a sleek minimalist tech conference badge resting on a wooden table with sharp printed text reading "VISION"', "VISION"),
    ("t14", 'a neon blue window sign in a rainy Tokyo noodle shop reading "RAMEN" with steam rising inside', "RAMEN"),
    ("t15", 'a vintage enamel street plaque mounted on textured limestone wall reading "RUE DE PARIS"', "RUE DE PARIS"),
    ("t16", 'a kraft paper coffee bag standing on a countertop with clean black minimalist label reading "ROAST"', "ROAST"),
    ("t17", 'a classic white subway tile station wall with a crisp black mosaic sign reading "CENTRAL"', "CENTRAL"),
    ("t18", 'a hand-lettered wooden beach shack sign under palm trees with bright turquoise text reading "SURF"', "SURF"),
    ("t19", 'a glowing pink neon wall sign inside a dimly lit retro arcade reading "PLAY" reflected on a polished floor', "PLAY"),
    ("t20", 'a brass plaque screwed onto a dark mahogany library door with engraved capital letters reading "ARCHIVE"', "ARCHIVE"),
    ("t21", 'a colorful street food truck side panel with bold painted lettering reading "TACOS" parked in a bustling plaza', "TACOS"),
    ("t22", 'a minimalist canvas tote bag hanging on a wooden peg with clean screen-printed black letters reading "STUDIO"', "STUDIO"),
    ("t23", 'a vintage green metal train station clock sign with crisp white typography reading "EXPRESS"', "EXPRESS"),
    ("t24", 'a matte black perfume bottle on travertine stone with crisp gold embossed text reading "NOIR"', "NOIR"),
    ("t25", 'a classic red-and-white metal diner sign glowing at dusk reading "DINER" against a twilight sky', "DINER"),
    ("t26", 'a wooden crate of fresh oranges at an outdoor farmers market with bold stenciled letters reading "FRESH"', "FRESH"),
    ("t27", 'a framed minimalist Bauhaus exhibition poster on a concrete wall with large geometric text reading "FORM"', "FORM"),
    ("t28", 'a snowy mountain ski resort wooden sign with crisp dark blue lettering reading "ALPINE" and pine trees behind', "ALPINE"),
    ("t29", 'a glass apothecary bottle on a dark shelf with an aged paper label printed clearly with "ELIXIR"', "ELIXIR"),
    ("t30", 'a bright yellow taxi roof light box glowing in the evening rain with sharp black text reading "TAXI"', "TAXI"),
]

OBJECTS_20 = [
    ("o01", "sunlit studio photograph of a handmade stoneware ceramic coffee mug on a warm oak table, soft morning shadows"),
    ("o02", "macro wildlife photograph of a red fox sitting alert in fresh white snow, sharp whiskers and winter fur"),
    ("o03", "close-up macro photograph of a blue morpho butterfly perched on a dew-covered green leaf, iridescent wing scales"),
    ("o04", "studio product shot of a mechanical skeleton wristwatch resting on dark slate, intricate brass gears and sapphire crystal"),
    ("o05", "still life of a cut crystal whiskey decanter and glass with amber liquid refracting afternoon sunlight on walnut wood"),
    ("o06", "macro photograph of a freshly baked flaky croissant dusted with powdered sugar on a dark ceramic plate"),
    ("o07", "vintage brass Leica rangefinder camera sitting on a leather travel journal beside a brass compass"),
    ("o08", "studio photograph of a translucent blown-glass jellyfish sculpture illuminated from below against a dark backdrop"),
    ("o09", "close-up of an antique carved wooden cello scroll and strings resting on velvet in warm stage light"),
    ("o10", "macro photograph of vibrant autumn maple leaves covered in tiny morning frost crystals"),
    ("o11", "minimalist studio shot of a matte white ceramic bonsai pot holding a gnarled miniature Japanese juniper tree"),
    ("o12", "detailed still life of ripe figs, pomegranates, and grapes arranged on a tarnished silver platter in chiaroscuro lighting"),
    ("o13", "close-up photograph of a snowy owl perched on a mossy birch branch, intense yellow eyes and fine feather barbs"),
    ("o14", "product photograph of classic leather hiking boots splashed with mud resting on rough granite rock"),
    ("o15", "macro photograph of colorful glass marbles scattered across a sunlit wooden floor casting caustic reflections"),
    ("o16", "studio photograph of an ornate Japanese cast-iron tetsubin teapot with rising wisps of steam on bamboo mat"),
    ("o17", "close-up of a vintage copper espresso machine pulling a rich golden crema shot into a demitasse glass"),
    ("o18", "detailed photograph of an emerald tree boa coiled around a wet tropical branch with glistening scales"),
    ("o19", "still life of stacked antique leather-bound books tied with twine and a lit brass candlestick"),
    ("o20", "macro photograph of a delicate dandelion seed head with water droplets illuminated by golden backlight"),
]

SCENES_20 = [
    ("s01", "cinematic shot of a vintage silver sports car parked on a dirt lane in a misty pine forest, moody overcast light"),
    ("s02", "rainy neon-lit Tokyo back alley at midnight with glowing lanterns, puddles reflecting magenta and cyan signs"),
    ("s03", "sweeping aerial view of terraced rice paddies in Bali at sunrise with low mist rolling across palm valleys"),
    ("s04", "grand Gothic cathedral interior with towering ribbed vaults and beams of colored light through stained glass"),
    ("s05", "cozy Norwegian timber fishing cabins on stilts along a calm fjord reflecting snow-capped peaks at blue hour"),
    ("s06", "dramatic wide shot of a lone red lighthouse on jagged basalt cliffs battered by towering North Atlantic waves"),
    ("s07", "sunlit Moroccan riad courtyard with intricate zellige tilework, carved stucco arches, and a central orange-tree fountain"),
    ("s08", "futuristic bioluminescent botanical conservatory dome at twilight with glass ribs and glowing exotic plants"),
    ("s09", "classic steam locomotive crossing a stone viaduct over a Scottish highland valley shrouded in autumn fog"),
    ("s10", "golden hour view of Venetian canal with moored gondolas and weathered terracotta palazzos reflecting in ripples"),
    ("s11", "expansive Martian canyon landscape with a detailed rover leaving wheel tracks across red dusty rock strata"),
    ("s12", "tranquil Kyoto bamboo grove path at dawn with soft sunbeams filtering through tall emerald stalks"),
    ("s13", "bustling sunlit Amalfi Coast cliffside village cascading down to turquoise Mediterranean water and sailboats"),
    ("s14", "interior of a cavernous historic European library with multi-tier mahogany galleries and ornate brass chandeliers"),
    ("s15", "wide desert landscape of towering Namib red sand dunes casting razor-sharp shadows under deep cobalt sky"),
    ("s16", "snowy Swiss alpine village at dusk with warm glowing chalet windows beneath the Matterhorn peak"),
    ("s17", "dramatic thunderstorm supercell rolling across golden Kansas wheat fields with a lone weathered barn"),
    ("s18", "minimalist brutalist concrete museum gallery overlooking the ocean with crisp geometric shadows"),
    ("s19", "crowded floating market in Thailand at sunrise with wooden boats piled high with tropical fruits and flowers"),
    ("s20", "quiet starlit campsite with a glowing orange tent beside a mirror-still alpine lake under the Milky Way"),
]


def build_prompts_100(base_seed: int = 1000):
    items = []
    idx = 0
    for pid, txt in PORTRAITS_30:
        items.append({"id": pid, "category": "portrait", "prompt": txt, "seed": base_seed + idx})
        idx += 1
    for pid, txt, target in TYPOGRAPHY_30:
        items.append({"id": pid, "category": "typography", "prompt": txt, "target_text": target, "seed": base_seed + idx})
        idx += 1
    for pid, txt in OBJECTS_20:
        items.append({"id": pid, "category": "object", "prompt": txt, "seed": base_seed + idx})
        idx += 1
    for pid, txt in SCENES_20:
        items.append({"id": pid, "category": "scene", "prompt": txt, "seed": base_seed + idx})
        idx += 1
    assert len(items) == 100
    return items


if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts_100.json")
    data = build_prompts_100()
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Wrote {len(data)} stratified prompts -> {out_path}")
