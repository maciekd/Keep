"""The notation of automations and scenes: what the assistant writes becomes HomeClaw's rows, a
value HomeClaw would take although it makes no sense is refused, and what is printed reads back."""
import pytest

from integrations.homeclaw.HomeClawModel import Unresolved
from integrations.homeclaw.HomeClawSettings import (
    Devices, action_lines, merged, parse_actions, parse_conditions, parse_revert, parse_setting, parse_time, parse_weekdays,
    parse_window, rows_match, setting_text)
from .conftest import ACCESSORIES, FLOOR_LAMP, HUE_LAMP, PLEJD_LAMP, SENSOR_A

TEMPERATURES = (10.0, 30.0)


@pytest.fixture
def devices():
    return Devices(ACCESSORIES)


@pytest.mark.parametrize("text, time", [("06:30", "06:30"), ("sunset - 30", "sunset-30"), ("Sunrise+15 min", "sunrise+15"),
                                        ("sunset-0", "sunset")])
def test_times(text, time):
    assert parse_time(text) == time


@pytest.mark.parametrize("text", ["6:30", "24:00", "noon", "sunset-1441", "06:30:00", ""])
def test_a_time_homeclaw_would_not_take_is_refused(text):
    with pytest.raises(Unresolved):
        parse_time(text)


@pytest.mark.parametrize("text, days", [("mon-fri", [2, 3, 4, 5, 6]), ("sat,sun", [1, 7]), ("fri-mon", [1, 2, 6, 7]),
                                        ("daily", []), ("mon-sun", []), ("Monday, wed", [2, 4])])
def test_weekdays_count_from_sunday_and_a_range_may_wrap(text, days):
    assert parse_weekdays(text) == days


def test_a_window_names_one_side_or_both_and_can_clear_one():
    assert parse_window("after sunset-30, before 23:00") == {"after": "sunset-30", "before": "23:00"}
    assert parse_window("before 07:00") == {"before": "07:00"}
    assert parse_window("after none") == {"after": None}
    assert parse_window("none") == {"after": None, "before": None}
    for text in ("sunset", "after 07:00 maybe", "after 07:00, after 08:00"):
        with pytest.raises(Unresolved):
            parse_window(text)


def test_the_revert_time_has_a_unit_and_ends_at_a_day():
    assert (parse_revert("10m"), parse_revert("24h"), parse_revert("none")) == (600, 86400, None)
    for text in ("10", "0s", "25h", "soon"):
        with pytest.raises(Unresolved):
            parse_revert(text)


def test_a_percentage_is_power_and_brightness_and_on_a_cover_its_position():
    assert parse_setting("on 40 %", "lightbulb", TEMPERATURES) == {"power": "true", "brightness": "40"}
    assert parse_setting("40%", "lightbulb", TEMPERATURES) == {"power": "true", "brightness": "40"}
    assert parse_setting("40%", "window_covering", TEMPERATURES) == {"target_position": "40"}
    assert parse_setting("closed", "window_covering", TEMPERATURES) == {"target_position": "0"}


@pytest.mark.parametrize("text", ["on 500%", "brightness=101", "brightness=-1", "brightness=on", "hue=400", "target_temperature=35",
                                  "off 40%", "dim", ""])
def test_a_setting_out_of_range_or_at_odds_with_itself_is_refused(text):
    with pytest.raises(Unresolved):
        parse_setting(text, "lightbulb", TEMPERATURES)


def test_hue_and_plejd_lamps_resolve_by_name_with_room_and_by_ref(devices):
    rows = parse_actions("Behind Sofa [Kitchen]: 35%; E1000001: off", devices, TEMPERATURES)
    assert [(r["accessory_id"], r["characteristic"], r["value"]) for r in rows] == [
        (HUE_LAMP, "power", "true"), (HUE_LAMP, "brightness", "35"), (PLEJD_LAMP, "power", "false")]


def test_a_shared_name_is_refused_with_the_refs_and_an_unknown_one_with_what_is_close(devices):
    with pytest.raises(Unresolved, match="A1000001.*A1000002.*A1000003"):
        devices.resolve("Climate Sensor T1")
    with pytest.raises(Unresolved, match="Floor Lamp"):
        devices.resolve("Reading lamp")


def test_an_accessory_named_twice_is_refused(devices):
    with pytest.raises(Unresolved, match="twice"):
        parse_actions("Floor Lamp: on; B6000001: off", devices, TEMPERATURES)


def test_what_is_printed_for_an_automation_can_be_written_back_unchanged(devices):
    """The copy of an old automation: every row the app reads out survives the trip through the text."""
    service = "D5000001-0000-4000-8000-000000000001"
    rows = [{"accessory_id": uid, "accessory": "x", "characteristic": c, "value": v} for uid, c, v in [
        (HUE_LAMP, "power", "1"), (HUE_LAMP, "brightness", "35"), (HUE_LAMP, "hue", "28.5"), (HUE_LAMP, "saturation", "60"),
        (PLEJD_LAMP, "power", "0"), (PLEJD_LAMP, "brightness", "12"), (FLOOR_LAMP, "brightness", "30")]]
    rows.append({"accessory_id": SENSOR_A, "accessory": "x", "characteristic": "power", "value": "1", "service_id": service})
    copied = parse_actions("\n".join(action_lines(rows, devices)), devices, TEMPERATURES)
    assert rows_match(copied, rows)
    assert copied[-1]["service_id"] == service


def test_rows_match_only_when_nothing_is_missing_added_or_different():
    row = {"accessory_id": FLOOR_LAMP, "characteristic": "power", "value": "true"}
    assert rows_match([row], [{**row, "value": "1"}])
    assert not rows_match([row], [])
    assert not rows_match([row], [row, {**row, "characteristic": "brightness", "value": "30"}])
    assert not rows_match([row], [{**row, "value": "0"}])


def test_a_condition_keeps_its_comparison(devices):
    row, = parse_conditions("Floor Lamp: brightness < 30", devices)
    assert (row["accessory_id"], row["property"], row["operator"], row["value"]) == (FLOOR_LAMP, "brightness", "<", "30")
    assert parse_conditions("Floor Lamp: power=on", devices)[0]["value"] == "true"
    assert parse_conditions("none", devices) == []


def test_a_change_keeps_what_it_does_not_name_except_what_would_contradict_it():
    warm = {"power": "1", "brightness": "80", "color_temperature": "344"}
    assert merged(warm, {"power": "true", "brightness": "40"}) == {"power": "true", "brightness": "40", "color_temperature": "344"}
    assert setting_text(merged(warm, {"power": "false"})) == "off"
    assert "color_temperature" not in merged(warm, {"hue": "20"})
    assert "hue" not in merged({"hue": "20", "saturation": "5"}, {"color_temperature": "300"})
