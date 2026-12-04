"""Fixed zero-shot landmark vocabulary.

Only prompts defined here are ever encoded by the inference service: the
endpoint accepts an image, never caller-supplied prompt text, so the response
vocabulary cannot be expanded per request. Every entry maps a famous, visually
distinctive landmark to the country and city it is located in.

The scores produced from these prototypes are image/text cosine similarities,
not calibrated probabilities, and a match is only a candidate explanation the
user still has to confirm.
"""

from __future__ import annotations

from dataclasses import dataclass

LANDMARK_PROMPT_TEMPLATE_VERSION = "streetclip-landmark-prompts-v2"
LANDMARK_MAX_CANDIDATES = 3


@dataclass(frozen=True, slots=True)
class Landmark:
    """One curated famous landmark and its prompt variants."""

    value: str
    label: str
    country_iso: str
    city: str
    city_zh: str
    prompts: tuple[str, ...]


LANDMARKS: tuple[Landmark, ...] = (
    Landmark(
        value="temple_of_heaven",
        label="天坛",
        country_iso="CN",
        city="Beijing",
        city_zh="北京",
        prompts=(
            "a photo of the Temple of Heaven in Beijing, China, a round blue-tiled hall on a tiered white marble terrace",
            "a photograph of the Hall of Prayer for Good Harvests at the Temple of Heaven",
        ),
    ),
    Landmark(
        value="forbidden_city",
        label="故宫",
        country_iso="CN",
        city="Beijing",
        city_zh="北京",
        prompts=(
            "a photo of the Forbidden City palace complex in Beijing, China, with red walls and golden roofs",
            "a photograph of the Forbidden City imperial palace in Beijing",
        ),
    ),
    Landmark(
        value="great_wall",
        label="长城",
        country_iso="CN",
        city="Beijing",
        city_zh="北京",
        prompts=(
            "a photo of the Great Wall of China running along mountain ridges",
            "a photograph of the Great Wall of China with watchtowers",
        ),
    ),
    Landmark(
        value="oriental_pearl",
        label="东方明珠",
        country_iso="CN",
        city="Shanghai",
        city_zh="上海",
        prompts=(
            "a photo of the Oriental Pearl TV Tower in Shanghai, China, a tall tower with large spheres",
            "a photograph of the Oriental Pearl Tower in the Shanghai skyline",
        ),
    ),
    Landmark(
        value="canton_tower",
        label="广州塔",
        country_iso="CN",
        city="Guangzhou",
        city_zh="广州",
        prompts=(
            "a photo of the Canton Tower in Guangzhou, China, a tall twisted lattice TV tower illuminated with rainbow LED colors at night",
            "a photograph of the Canton Tower rising above the Pearl River in the Guangzhou skyline",
        ),
    ),
    Landmark(
        value="terracotta_army",
        label="兵马俑",
        country_iso="CN",
        city="Xi'an",
        city_zh="西安",
        prompts=(
            "a photo of the Terracotta Army pits in Xi'an, China, rows of clay soldiers",
            "a photograph of the Terracotta Warriors museum hall",
        ),
    ),
    Landmark(
        value="potala_palace",
        label="布达拉宫",
        country_iso="CN",
        city="Lhasa",
        city_zh="拉萨",
        prompts=(
            "a photo of the Potala Palace in Lhasa, Tibet, a white and red palace on a hill",
            "a photograph of the Potala Palace in Tibet",
        ),
    ),
    Landmark(
        value="tokyo_tower",
        label="东京塔",
        country_iso="JP",
        city="Tokyo",
        city_zh="东京",
        prompts=(
            "a photo of Tokyo Tower, a red and white lattice tower in Tokyo, Japan",
            "a photograph of Tokyo Tower at night",
        ),
    ),
    Landmark(
        value="tokyo_skytree",
        label="东京晴空塔",
        country_iso="JP",
        city="Tokyo",
        city_zh="东京",
        prompts=(
            "a photo of the Tokyo Skytree broadcasting tower in Japan",
            "a photograph of Tokyo Skytree against the sky",
        ),
    ),
    Landmark(
        value="kinkaku_ji",
        label="金阁寺",
        country_iso="JP",
        city="Kyoto",
        city_zh="京都",
        prompts=(
            "a photo of Kinkaku-ji, the golden pavilion temple in Kyoto, Japan, reflected in a pond",
            "a photograph of the golden temple Kinkaku-ji in Kyoto",
        ),
    ),
    Landmark(
        value="gyeongbokgung",
        label="景福宫",
        country_iso="KR",
        city="Seoul",
        city_zh="首尔",
        prompts=(
            "a photo of Gyeongbokgung Palace in Seoul, South Korea, with traditional tiled roofs",
            "a photograph of the Gyeongbokgung Palace gate in Seoul",
        ),
    ),
    Landmark(
        value="n_seoul_tower",
        label="N首尔塔",
        country_iso="KR",
        city="Seoul",
        city_zh="首尔",
        prompts=(
            "a photo of N Seoul Tower on Namsan mountain in Seoul, South Korea",
            "a photograph of the N Seoul Tower observation tower",
        ),
    ),
    Landmark(
        value="petronas_towers",
        label="双子塔",
        country_iso="MY",
        city="Kuala Lumpur",
        city_zh="吉隆坡",
        prompts=(
            "a photo of the Petronas Twin Towers in Kuala Lumpur, Malaysia, two identical silver skyscrapers joined by a skybridge",
            "a photograph of the Petronas Towers at dusk in Kuala Lumpur",
        ),
    ),
    Landmark(
        value="marina_bay_sands",
        label="滨海湾金沙",
        country_iso="SG",
        city="Singapore",
        city_zh="新加坡",
        prompts=(
            "a photo of Marina Bay Sands hotel in Singapore, three towers with a ship-shaped roof deck",
            "a photograph of Marina Bay Sands and the Singapore skyline",
        ),
    ),
    Landmark(
        value="merlion",
        label="鱼尾狮",
        country_iso="SG",
        city="Singapore",
        city_zh="新加坡",
        prompts=(
            "a photo of the Merlion statue spouting water in Singapore",
            "a photograph of the Merlion park in Singapore",
        ),
    ),
    Landmark(
        value="grand_palace_bangkok",
        label="大皇宫",
        country_iso="TH",
        city="Bangkok",
        city_zh="曼谷",
        prompts=(
            "a photo of the Grand Palace in Bangkok, Thailand, with golden spires and ornate roofs",
            "a photograph of the Grand Palace temple buildings in Bangkok",
        ),
    ),
    Landmark(
        value="wat_arun",
        label="郑王庙",
        country_iso="TH",
        city="Bangkok",
        city_zh="曼谷",
        prompts=(
            "a photo of Wat Arun, the temple of dawn with a tall decorated prang, in Bangkok, Thailand",
            "a photograph of Wat Arun beside the Chao Phraya river",
        ),
    ),
    Landmark(
        value="burj_khalifa",
        label="哈利法塔",
        country_iso="AE",
        city="Dubai",
        city_zh="迪拜",
        prompts=(
            "a photo of the Burj Khalifa skyscraper in Dubai, United Arab Emirates",
            "a photograph of the Burj Khalifa tower rising above Dubai",
        ),
    ),
    Landmark(
        value="statue_of_liberty",
        label="自由女神像",
        country_iso="US",
        city="New York City",
        city_zh="纽约",
        prompts=(
            "a photo of the Statue of Liberty in New York harbor, USA",
            "a photograph of the Statue of Liberty holding a torch",
        ),
    ),
    Landmark(
        value="golden_gate_bridge",
        label="金门大桥",
        country_iso="US",
        city="San Francisco",
        city_zh="旧金山",
        prompts=(
            "a photo of the Golden Gate Bridge in San Francisco, USA, an orange suspension bridge",
            "a photograph of the Golden Gate Bridge in fog",
        ),
    ),
    Landmark(
        value="big_ben",
        label="大本钟",
        country_iso="GB",
        city="London",
        city_zh="伦敦",
        prompts=(
            "a photo of Big Ben and the Palace of Westminster in London, England",
            "a photograph of the Elizabeth Tower clock tower in London",
        ),
    ),
    Landmark(
        value="tower_bridge",
        label="伦敦塔桥",
        country_iso="GB",
        city="London",
        city_zh="伦敦",
        prompts=(
            "a photo of Tower Bridge in London, England, a Victorian suspension bridge with two towers",
            "a photograph of Tower Bridge over the Thames in London",
        ),
    ),
    Landmark(
        value="eiffel_tower",
        label="埃菲尔铁塔",
        country_iso="FR",
        city="Paris",
        city_zh="巴黎",
        prompts=(
            "a photo of the Eiffel Tower in Paris, France",
            "a photograph of the Eiffel Tower from the Champ de Mars",
        ),
    ),
    Landmark(
        value="louvre",
        label="卢浮宫",
        country_iso="FR",
        city="Paris",
        city_zh="巴黎",
        prompts=(
            "a photo of the Louvre Museum in Paris, France, with its glass pyramid courtyard",
            "a photograph of the Louvre palace and glass pyramid",
        ),
    ),
    Landmark(
        value="colosseum",
        label="斗兽场",
        country_iso="IT",
        city="Rome",
        city_zh="罗马",
        prompts=(
            "a photo of the Colosseum in Rome, Italy",
            "a photograph of the Roman Colosseum amphitheatre",
        ),
    ),
    Landmark(
        value="leaning_tower_pisa",
        label="比萨斜塔",
        country_iso="IT",
        city="Pisa",
        city_zh="比萨",
        prompts=(
            "a photo of the Leaning Tower of Pisa in Italy",
            "a photograph of the Leaning Tower of Pisa beside the cathedral",
        ),
    ),
    Landmark(
        value="sagrada_familia",
        label="圣家堂",
        country_iso="ES",
        city="Barcelona",
        city_zh="巴塞罗那",
        prompts=(
            "a photo of the Sagrada Familia basilica in Barcelona, Spain",
            "a photograph of Sagrada Familia with its tall spires",
        ),
    ),
    Landmark(
        value="taj_mahal",
        label="泰姬陵",
        country_iso="IN",
        city="Agra",
        city_zh="阿格拉",
        prompts=(
            "a photo of the Taj Mahal in Agra, India, a white marble mausoleum with domes",
            "a photograph of the Taj Mahal reflected in the water",
        ),
    ),
    Landmark(
        value="sydney_opera_house",
        label="悉尼歌剧院",
        country_iso="AU",
        city="Sydney",
        city_zh="悉尼",
        prompts=(
            "a photo of the Sydney Opera House with white shell roofs, Australia",
            "a photograph of the Sydney Opera House beside the harbour",
        ),
    ),
    Landmark(
        value="christ_the_redeemer",
        label="救世基督像",
        country_iso="BR",
        city="Rio de Janeiro",
        city_zh="里约热内卢",
        prompts=(
            "a photo of Christ the Redeemer statue on Corcovado mountain in Rio de Janeiro, Brazil",
            "a photograph of the Christ the Redeemer statue overlooking Rio",
        ),
    ),
    Landmark(
        value="pyramids_giza",
        label="吉萨金字塔",
        country_iso="EG",
        city="Cairo",
        city_zh="开罗",
        prompts=(
            "a photo of the Giza pyramids in Egypt",
            "a photograph of the Great Pyramid of Giza in the desert",
        ),
    ),
    Landmark(
        value="saint_basils_cathedral",
        label="圣瓦西里大教堂",
        country_iso="RU",
        city="Moscow",
        city_zh="莫斯科",
        prompts=(
            "a photo of Saint Basil's Cathedral in Moscow, Russia, with colorful onion domes",
            "a photograph of Saint Basil's Cathedral on Red Square",
        ),
    ),
    Landmark(
        value="hagia_sophia",
        label="圣索菲亚",
        country_iso="TR",
        city="Istanbul",
        city_zh="伊斯坦布尔",
        prompts=(
            "a photo of Hagia Sophia in Istanbul, Turkey, a large domed mosque",
            "a photograph of Hagia Sophia and its minarets",
        ),
    ),
    Landmark(
        value="acropolis",
        label="帕特农神庙",
        country_iso="GR",
        city="Athens",
        city_zh="雅典",
        prompts=(
            "a photo of the Parthenon temple on the Acropolis in Athens, Greece",
            "a photograph of the Acropolis and Parthenon ruins",
        ),
    ),
)

#: Generic concepts used only as a guard: a landmark claim is suppressed when
#: an ordinary-scene prompt is at least as similar to the image.
GENERIC_PROMPTS: tuple[str, ...] = (
    "a photo of an ordinary city skyline with no famous landmark",
    "a photo of a generic modern glass office building",
    "a photo of an ordinary residential street with cars",
    "a photo of a generic temple building with tiled roofs",
    "a photo of an ordinary street-level photo with no distinctive landmark",
)
