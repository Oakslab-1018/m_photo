"""Fixed, bounded vocabulary for zero-shot StreetCLIP scene analysis.

Only prompts defined here are ever encoded.  The endpoint accepts an image,
never caller-supplied prompt text, so the response vocabulary cannot be
arbitrarily expanded per request.  Each option carries a small number of
English street-scene prompts plus a fixed Chinese display label.

These labels are semantic hypotheses from image/text cosine comparison.  They
are not object detections, calibrated probabilities or geographic evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

SCENE_PROMPT_TEMPLATE_VERSION = "streetclip-scene-prompts-v4"

# Deliberately conservative and intentionally uncalibrated.  A group whose two
# best cosine scores are closer than this is flagged uncertain for review.
SCENE_UNCERTAIN_MARGIN_THRESHOLD = 0.05
SCENE_MAX_CANDIDATES = 2


@dataclass(frozen=True, slots=True)
class SceneOption:
    """One fixed scene concept and its curated prompt variants."""

    value: str
    label: str
    prompts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SceneGroupDefinition:
    """One fixed dimension and its bounded option set."""

    dimension: str
    options: tuple[SceneOption, ...]


SCENE_GROUPS: tuple[SceneGroupDefinition, ...] = (
    SceneGroupDefinition(
        dimension="road",
        options=(
            SceneOption(
                value="arterial_road",
                label="主干道",
                prompts=(
                    "a street-level photo of a wide urban arterial road with multiple lanes",
                    "a city road with heavy traffic and multiple vehicle lanes",
                ),
            ),
            SceneOption(
                value="local_street",
                label="城市街道",
                prompts=(
                    "a street-level photo of a narrow city street between buildings",
                    "a local street in a built-up urban area",
                ),
            ),
            SceneOption(
                value="residential_lane",
                label="住宅道路",
                prompts=(
                    "a residential lane between homes",
                    "a quiet street in a residential neighborhood",
                ),
            ),
            SceneOption(
                value="highway",
                label="高速公路",
                prompts=(
                    "a highway or motorway photographed from the roadside",
                    "a multi-lane high-speed road with grade separation",
                ),
            ),
            SceneOption(
                value="unpaved_road",
                label="土路或碎石路",
                prompts=(
                    "a dirt track or gravel track with visible tire ruts and loose stones",
                    "a rough unpaved country track between fields",
                ),
            ),
            SceneOption(
                value="pedestrian_way",
                label="步行道",
                prompts=(
                    "a paved pedestrian sidewalk or walkway",
                    "a pedestrian-only path or plaza",
                ),
            ),
        ),
    ),
    SceneGroupDefinition(
        dimension="building",
        options=(
            SceneOption(
                value="high_rise",
                label="高层建筑",
                prompts=(
                    "a street scene dominated by tall high-rise towers",
                    "many-story apartment or office towers seen from street level",
                ),
            ),
            SceneOption(
                value="mid_rise",
                label="中层建筑",
                prompts=(
                    "a street lined with mid-rise apartment or office buildings",
                    "four to ten story urban buildings along a street",
                ),
            ),
            SceneOption(
                value="low_rise",
                label="低层建筑",
                prompts=(
                    "a street lined with low-rise houses",
                    "single-family or small residential buildings along a street",
                ),
            ),
            SceneOption(
                value="historic_masonry",
                label="历史砖石建筑",
                prompts=(
                    "a street with historic brick or stone buildings",
                    "older masonry architecture along a street",
                ),
            ),
            SceneOption(
                value="commercial_storefront",
                label="商业店面",
                prompts=(
                    "a street with ground-floor shops and storefronts",
                    "a commercial retail street with signs and shop windows",
                ),
            ),
            SceneOption(
                value="industrial_warehouse",
                label="工业或仓储建筑",
                prompts=(
                    "a street with warehouses or industrial buildings",
                    "an industrial district with large utilitarian structures",
                ),
            ),
        ),
    ),
    SceneGroupDefinition(
        dimension="vegetation",
        options=(
            SceneOption(
                value="street_trees",
                label="行道树",
                prompts=(
                    "street trees lining an urban road",
                    "a tree-lined sidewalk or avenue",
                ),
            ),
            SceneOption(
                value="dense_green",
                label="茂密绿地",
                prompts=(
                    "dense green forest foliage and thick undergrowth",
                    "lush green vegetation covering the ground and hillside",
                ),
            ),
            SceneOption(
                value="sparse_green",
                label="稀疏植被",
                prompts=(
                    "only sparse vegetation on mostly bare ground",
                    "a nearly bare scene with very little greenery",
                ),
            ),
            SceneOption(
                value="grass_lawn",
                label="草地或草坪",
                prompts=(
                    "a grassy lawn meadow or field of green grass",
                    "a mowed grass area or open grassland",
                ),
            ),
            SceneOption(
                value="flowering_plants",
                label="花卉植物",
                prompts=(
                    "flowering plants and shrubs in bloom",
                    "colorful flowers among green vegetation",
                ),
            ),
            SceneOption(
                value="dry_vegetation",
                label="干燥植被",
                prompts=(
                    "dry brown scrub and arid vegetation",
                    "dry brush in a parched landscape",
                ),
            ),
        ),
    ),
    SceneGroupDefinition(
        dimension="terrain",
        options=(
            SceneOption(
                value="flat_ground",
                label="平坦地面",
                prompts=(
                    "flat level ground with no apparent slope",
                    "a level open area without hills",
                ),
            ),
            SceneOption(
                value="sloped_ground",
                label="坡地",
                prompts=(
                    "a noticeable slope or incline of the ground",
                    "terrain rising or descending on a hillside",
                ),
            ),
            SceneOption(
                value="hilly",
                label="丘陵",
                prompts=(
                    "rolling green hills and low ridges",
                    "hilly terrain with hills rising gently",
                ),
            ),
            SceneOption(
                value="mountainous",
                label="山地",
                prompts=(
                    "steep forested mountain slopes and peaks",
                    "a mountainous landscape with rugged high terrain",
                ),
            ),
            SceneOption(
                value="valley",
                label="谷地",
                prompts=(
                    "a deep valley between steep slopes or mountains",
                    "a low valley surrounded by elevated terrain",
                ),
            ),
            SceneOption(
                value="coastal_lowland",
                label="沿海低地",
                prompts=(
                    "low coastal terrain beside the water",
                    "flat land next to the sea or ocean",
                ),
            ),
        ),
    ),
    SceneGroupDefinition(
        dimension="surface",
        options=(
            SceneOption(
                value="sand_desert",
                label="沙地或沙漠",
                prompts=(
                    "a desert of golden sand",
                    "sand dunes in a desert",
                    "a sandy desert under the sun",
                ),
            ),
            SceneOption(
                value="bare_rock",
                label="裸露岩石",
                prompts=(
                    "bare rock or weathered stone surface",
                    "a cliff or structure made of rough stone",
                ),
            ),
            SceneOption(
                value="bare_soil",
                label="裸土或泥地",
                prompts=(
                    "bare soil or dirt ground",
                    "dry earth without vegetation",
                ),
            ),
            SceneOption(
                value="grass_ground",
                label="草地",
                prompts=(
                    "ground covered with green grass",
                    "a grassy field or lawn surface",
                ),
            ),
            SceneOption(
                value="snow_ice",
                label="雪地或冰面",
                prompts=(
                    "snow-covered ground",
                    "ice and snow surface",
                ),
            ),
            SceneOption(
                value="paved_ground",
                label="铺装地面",
                prompts=(
                    "paved asphalt or concrete ground",
                    "a paved road or plaza surface",
                ),
            ),
        ),
    ),
    SceneGroupDefinition(
        dimension="water",
        options=(
            SceneOption(
                value="no_visible_water",
                label="未见水体",
                prompts=(
                    "a dry scene with no visible body of water",
                    "a landscape without any river lake or sea",
                ),
            ),
            SceneOption(
                value="river",
                label="河流",
                prompts=(
                    "a clear river or stream flowing through a natural landscape",
                    "moving river water with visible current and a rocky riverbed",
                ),
            ),
            SceneOption(
                value="lake",
                label="湖泊",
                prompts=(
                    "a clear turquoise lake with calm still water",
                    "a mountain lake with clear shallow water over a rocky lakebed",
                ),
            ),
            SceneOption(
                value="sea_ocean",
                label="海洋",
                prompts=(
                    "open sea or ocean water stretching to the horizon",
                    "coastal ocean water and shoreline",
                ),
            ),
            SceneOption(
                value="canal",
                label="运河",
                prompts=(
                    "a narrow canal with still water",
                    "an urban canal lined with buildings",
                ),
            ),
            SceneOption(
                value="pond_fountain",
                label="水池或喷泉",
                prompts=(
                    "a small pond or fountain with calm water",
                    "a decorative water feature with a jet or basin",
                ),
            ),
        ),
    ),
    SceneGroupDefinition(
        dimension="vehicle",
        options=(
            SceneOption(
                value="cars",
                label="汽车",
                prompts=(
                    "a street scene with passenger cars",
                    "multiple automobiles on a road",
                ),
            ),
            SceneOption(
                value="motorcycles_scooters",
                label="摩托车或踏板车",
                prompts=(
                    "motorcycles or scooters on a street",
                    "a street scene with a motorbike or scooter",
                ),
            ),
            SceneOption(
                value="bicycles",
                label="自行车",
                prompts=(
                    "bicycles on or beside a street",
                    "a street scene with a bicycle",
                ),
            ),
            SceneOption(
                value="buses",
                label="公交车",
                prompts=(
                    "a bus on a city street",
                    "public buses visible on a road",
                ),
            ),
            SceneOption(
                value="trucks",
                label="卡车",
                prompts=(
                    "trucks on a street or road",
                    "a street scene with a delivery truck or lorry",
                ),
            ),
            SceneOption(
                value="no_visible_vehicles",
                label="未见车辆",
                prompts=(
                    "a street scene with no visible vehicles",
                    "an empty road or pedestrian area without cars buses or trucks",
                ),
            ),
        ),
    ),
    SceneGroupDefinition(
        dimension="vegetation_type",
        options=(
            SceneOption(
                value="palm_trees",
                label="棕榈树",
                prompts=(
                    "tall palm trees along a road or coastline",
                    "a tropical scene with palm trees",
                ),
            ),
            SceneOption(
                value="conifer_trees",
                label="针叶树",
                prompts=(
                    "conifer or pine trees with dark evergreen needles",
                    "a forest of pine or fir trees",
                ),
            ),
            SceneOption(
                value="broadleaf_trees",
                label="阔叶树",
                prompts=(
                    "broadleaf deciduous trees with wide green leaves",
                    "leafy green deciduous trees",
                ),
            ),
            SceneOption(
                value="bamboo",
                label="竹林",
                prompts=(
                    "a dense grove of tall green bamboo",
                    "bamboo stalks growing together",
                ),
            ),
            SceneOption(
                value="cactus_scrub",
                label="仙人掌或荒漠灌木",
                prompts=(
                    "cactus plants or thorny desert scrub",
                    "dry desert shrubs and cacti",
                ),
            ),
            SceneOption(
                value="no_vegetation",
                label="无植被",
                prompts=(
                    "a scene with no trees or plants at all",
                    "bare ground without any vegetation",
                ),
            ),
        ),
    ),
    SceneGroupDefinition(
        dimension="utility",
        options=(
            SceneOption(
                value="overhead_power_lines",
                label="架空电线",
                prompts=(
                    "overhead utility power lines strung between poles",
                    "electrical wires on poles above a street",
                ),
            ),
            SceneOption(
                value="wooden_utility_poles",
                label="木质电线杆",
                prompts=(
                    "wooden utility poles along a road",
                    "telephone poles made of wood with wires",
                ),
            ),
            SceneOption(
                value="concrete_utility_poles",
                label="混凝土电线杆",
                prompts=(
                    "concrete utility poles with overhead wires",
                    "cement power poles beside a street",
                ),
            ),
            SceneOption(
                value="no_visible_utility",
                label="未见电线杆或电线",
                prompts=(
                    "a scene with no utility poles or overhead wires",
                    "no power lines or poles visible",
                ),
            ),
        ),
    ),
)

SCENE_DIMENSIONS: tuple[str, ...] = tuple(group.dimension for group in SCENE_GROUPS)
SCENE_GROUP_BY_DIMENSION: dict[str, SceneGroupDefinition] = {
    group.dimension: group for group in SCENE_GROUPS
}


def iter_scene_prompts() -> tuple[str, ...]:
    """Return prompts in a deterministic group/option/variant order."""
    return tuple(
        prompt
        for group in SCENE_GROUPS
        for option in group.options
        for prompt in option.prompts
    )


__all__ = [
    "SCENE_DIMENSIONS",
    "SCENE_GROUP_BY_DIMENSION",
    "SCENE_GROUPS",
    "SCENE_MAX_CANDIDATES",
    "SCENE_PROMPT_TEMPLATE_VERSION",
    "SCENE_UNCERTAIN_MARGIN_THRESHOLD",
    "SceneGroupDefinition",
    "SceneOption",
    "iter_scene_prompts",
]