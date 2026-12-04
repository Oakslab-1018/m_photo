from app.services.city_labels import city_name_zh
from app.services.city_name_localizer import ensure_chinese_names


class FakeClient:
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping
        self.calls: list[list[dict]] = []

    def translate_city_names(self, cities: list[dict]) -> dict[str, str]:
        self.calls.append(list(cities))
        return self.mapping


def test_fills_missing_chinese_name_and_remembers_it():
    rows = [
        {
            "city_id": "990001",
            "name": "Klang Valley Test",
            "name_zh": "Klang Valley Test",
            "iso": "MY",
        }
    ]
    client = FakeClient({"Klang Valley Test": "巴生谷"})
    ensure_chinese_names(rows, client=client)

    assert rows[0]["name_zh"] == "巴生谷"
    assert client.calls == [[{"name": "Klang Valley Test", "country": "MY"}]]
    # 进程内缓存让对话/地图等其它链路复用同一译名。
    assert city_name_zh("990001", "Klang Valley Test") == "巴生谷"


def test_skips_rows_that_already_have_chinese_names():
    rows = [
        {"city_id": "1735161", "name": "Kuala Lumpur", "name_zh": "吉隆坡", "iso": "MY"}
    ]
    client = FakeClient({})
    ensure_chinese_names(rows, client=client)

    assert rows[0]["name_zh"] == "吉隆坡"
    assert client.calls == []


def test_without_client_keeps_original_name():
    rows = [{"city_id": "990002", "name": "No Model Town", "iso": "MY"}]
    ensure_chinese_names(rows, client=None)

    assert rows[0].get("name_zh") is None


def test_rejects_model_output_without_chinese_characters():
    rows = [
        {
            "city_id": "990003",
            "name": "English Only Town",
            "name_zh": "English Only Town",
            "iso": "MY",
        }
    ]
    client = FakeClient({"English Only Town": "English Only Town"})
    ensure_chinese_names(rows, client=client)

    assert rows[0]["name_zh"] == "English Only Town"
