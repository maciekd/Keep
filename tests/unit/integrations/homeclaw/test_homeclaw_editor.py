"""Creating and editing automations against a home that keeps what is written to it: the dry run
comes first and stops what HomeClaw objects to, nothing is written on a refusal, the card says
before and after, and success is only what the read-back shows."""
import copy
from unittest.mock import patch

import pytest

from integrations.homeclaw.HomeClawIntegration import HomeClawIntegration
from tests.unit.waiting import FAILURE_BOUND
from .conftest import (
    ACCESSORIES, AUTOMATION_DETAIL, AUTOMATIONS, AWNING, BUTTON, FLOOR_LAMP, HIDDEN_SET, HUE_LAMP, MORNING, PLEJD_LAMP, SCENE_ACTIONS,
    SCENES, SENSOR_A, ok)

GOOD_NIGHT = SCENES[0]["id"]
REMOTE = "B7000001-0000-4000-8000-000000000001"
EVENING = "A7000003-0000-4000-8000-000000000003"
WRITES = ("create_automation", "create_time_automation", "create_presence_automation", "edit_automation", "enable_automation",
          "update_scene")
SUMMARIES = {"arrives": "when anyone arrives", "last_leaves": "when the last person leaves"}


def fail(text):
    return {"success": False, "error": text}


class LiveHome:
    """HomeClaw's write commands over the fictional house, as the app behaves: a dry run changes
    nothing, `update_scene` replaces the list and skips a row it cannot resolve with a warning, a
    brightness of 500 is fine, a hidden action set cannot be written and `true` reads back as `1`."""

    def __init__(self, app):
        self.app = app
        self.accessories = copy.deepcopy(ACCESSORIES) + [
            {"id": REMOTE, "name": "Wall Remote", "room": "Kitchen", "category": "programmable_switch", "reachable": True}]
        self.automations = {a["id"]: {**copy.deepcopy(a), **copy.deepcopy(AUTOMATION_DETAIL[a["id"]])} for a in AUTOMATIONS}
        self.automations[BUTTON]["events"] = [{"type": "characteristic", "trigger_type": "button", "accessory_id": REMOTE,
                                               "characteristic": "input_event", "trigger_value": 0, "service_index": 1}]
        self.automations[EVENING] = {
            "id": EVENING, "name": "Evening Light", "enabled": True, "trigger_type": "significant_time", "duration_seconds": 600,
            "event_summary": "at sunset-30m (off after 10m) (+2 conditions)", "events": [],
            "conditions": [{"type": "time", "relation": "after", "event": "sunset", "summary": "after sunset"},
                           {"type": "time", "relation": "before", "time": "23:00", "summary": "before 23:00"}],
            "action_sets": [{"id": GOOD_NIGHT, "name": "Good Night"}]}
        self.actions = copy.deepcopy(SCENE_ACTIONS)
        self.actions[GOOD_NIGHT] = [self.row(FLOOR_LAMP, "power", "1"), self.row(FLOOR_LAMP, "brightness", "30"),
                                    self.row(AWNING, "target_position", "0")]
        self.names = {GOOD_NIGHT: "Good Night", SCENES[1]["id"]: "Movie Evening"}
        self.actions[SCENES[1]["id"]] = [self.row(HUE_LAMP, "power", "1")]
        self.uncounted = {}         # scene id → actions it holds that are no accessory setting
        app.replies.update({
            "list_accessories": lambda args: ok(self.accessories), "list_scenes": lambda args: ok(self.scenes()),
            "list_automations": lambda args: ok([self.shown(a) for a in self.automations.values()]),
            "get_automation": lambda args: ok(self.shown(self.automations[args["id"]])),
            "get_scene": lambda args: ok({"id": args["id"], "actions": self.actions[args["id"]]}),
            "create_time_automation": self.create, "create_presence_automation": self.create, "create_automation": self.create,
            "edit_automation": self.edit, "enable_automation": self.enable, "update_scene": self.update})

    @staticmethod
    def row(uid, characteristic, value):
        name = next(a["name"] for a in ACCESSORIES if a["id"] == uid)
        return {"accessory": name, "accessory_id": uid, "characteristic": characteristic, "value": {"true": "1", "false": "0"}.get(value, value)}

    def count(self, scene_id):
        return len(self.actions[scene_id]) + self.uncounted.get(scene_id, 0)

    def scenes(self):
        hidden = [{"id": HIDDEN_SET, "name": "F2000001-0000-4000-8000-0000000000AA", "hidden": True, "action_count": 4}]
        return [{"id": i, "name": n, "action_count": self.count(i)} for i, n in self.names.items()] + hidden

    def shown(self, automation):
        return {**automation, "action_sets": [{**s, "action_count": self.count(s["id"])} for s in automation["action_sets"]]}

    def conditions(self, args):
        out = [{"type": "weekdays", "weekdays": args["weekdays"]}] if args.get("weekdays") else []
        for relation in ("after", "before"):
            for value in args.get(f"time_{relation}") or []:
                event = value[:7] if value.startswith("sunrise") else value[:6]
                out.append({"type": "time", "relation": relation, **({"event": event} if value.startswith("sun") else {"time": value})})
        return out + [{"type": "characteristic", "accessory_id": c["accessory"], "property": c["property"],
                       "operator": c["operator"], "value": {"true": "1", "false": "0"}.get(c["value"], c["value"])}
                      for c in args.get("conditions") or []]

    def when(self, args):
        if time := args.get("time"):
            sun = time.startswith("sun")
            return {"trigger_type": "significant_time" if sun else "calendar", "events": [],
                    "event_summary": f"at {time}{'m' if sun and time[-1].isdigit() else ''}", **({} if sun else {"fire_time": time})}
        if event := args.get("presence_event"):
            return {"trigger_type": "presence", "event_summary": SUMMARIES[event],
                    "events": [{"type": "presence", "trigger_type": "presence", "summary": SUMMARIES[event]}]}
        button = "press_type" in args
        return {"trigger_type": "button" if button else "characteristic", "event_summary": "a device", "events": [
            {"type": "characteristic", "trigger_type": "button" if button else "characteristic", "accessory_id": args["accessory_id"],
             "characteristic": args.get("characteristic", "input_event"), "service_index": int(args.get("service_index") or 1),
             "trigger_value": int(args["press_type"]) if button else args["trigger_value"]}]}

    def create(self, args):
        if args.get("dry_run") == "true":
            return ok({"dry_run": True, "action_count": len(args.get("actions") or [])})
        number = len(self.automations) + 1
        uid, scene = f"A8{number:06}-0000-4000-8000-000000000001", args.get("scene_id")
        if not scene:
            scene = f"F8{number:06}-0000-4000-8000-000000000001"
            self.names[scene] = args["name"]
            self.actions[scene] = [self.row(r["accessory"], r["property"], r["value"]) for r in args["actions"]]
        self.automations[uid] = {"id": uid, "name": args["name"], "enabled": True, **self.when(args),
                                 "duration_seconds": int(args["duration_seconds"]) if args.get("duration_seconds") else None,
                                 "conditions": self.conditions(args), "action_sets": [{"id": scene, "name": self.names[scene]}]}
        return ok({"id": uid, "dry_run": False})

    def edit(self, args):
        if args.get("dry_run") == "true":
            return ok({"dry_run": True})
        automation = self.automations[args["id"]]
        if "new_name" in args:
            automation["name"] = args["new_name"]
        if "time" in args:
            automation.update(self.when(args))
        replaced = {"weekdays": "weekdays" in args, "characteristic": "conditions" in args, "time": "time_after" in args}
        automation["conditions"] = [c for c in automation["conditions"] or [] if not replaced.get(c["type"])] + self.conditions(args)
        if "duration_seconds" in args or "clear_duration" in args:
            automation["duration_seconds"] = int(args.get("duration_seconds") or 0) or None
        return ok({"dry_run": False, "verified": True})

    def enable(self, args):
        self.automations[args["id"]]["enabled"] = args["enabled"] == "true"
        return ok({"enabled": args["enabled"] == "true"})

    def update(self, args):
        known = {a["id"] for a in self.accessories}
        taken = [r for r in args["actions"] if r["accessory_id"] in known]
        warnings = [f"Accessory not found: {r['accessory_id']}" for r in args["actions"] if r["accessory_id"] not in known]
        if args.get("dry_run") == "true":
            return ok({"dry_run": True, "existing_action_count": self.count(args["id"]), "resolved_actions": len(taken), "warnings": warnings})
        self.actions[args["id"]] = [self.row(r["accessory_id"], r["characteristic"], r["value"]) for r in taken]
        return ok({"updated": True, "warnings": warnings})

    def written(self):
        """The writes that were no dry run, as (command, args)."""
        return [(r["command"], r["args"]) for r in self.app.requests if r["command"] in WRITES and r["args"].get("dry_run") != "true"]

    def dry_runs(self):
        return [r["command"] for r in self.app.requests if r["command"] in WRITES and r["args"].get("dry_run") == "true"]

    def named(self, name):
        return next(a for a in self.automations.values() if a["name"] == name)


@pytest.fixture
def home(app):
    return LiveHome(app)


@pytest.fixture
def ask(commands_instance, homeclaw, home):
    """Asks as the approval gate does: a refusal ends it, else the card is made and the command run."""
    def run(command, *params):
        params = list(params)
        run.card = None
        if refusal := commands_instance.refusal(command, params):
            return refusal
        run.card = commands_instance.approval_card(command, params)
        assert not home.written(), "written before the approval"
        commands_instance.run(command, params)
        commands_instance.wait_for_background(timeout=FAILURE_BOUND)
        return commands_instance.command_processor.set_command_reply.call_args.args[0]
    with patch.object(HomeClawIntegration, "get_instance", return_value=homeclaw):
        yield run


class TestCreate:
    def test_a_clock_automation_with_lamps_of_every_brand_is_made_read_back_and_editable(self, ask, home):
        reply = ask("homekit_automation_create", "Dawn", "06:30", "Behind Sofa: on 35%; Ceiling [Kitchen]: 12%; Floor Lamp: off",
                    "mon-fri", "", "", "10m")
        assert "confirmed" in reply and "Not confirmed" not in reply
        assert home.dry_runs() and [c for c, _ in home.written()] == ["create_time_automation"]
        made = home.named("Dawn")
        assert made["fire_time"] == "06:30" and made["duration_seconds"] == 600
        assert {(r["accessory_id"], r["characteristic"], r["value"]) for r in home.actions[made["action_sets"][0]["id"]]} == {
            (HUE_LAMP, "power", "1"), (HUE_LAMP, "brightness", "35"), (PLEJD_LAMP, "power", "1"), (PLEJD_LAMP, "brightness", "12"),
            (FLOOR_LAMP, "power", "0")}
        card = ask.card.as_text()
        assert "06:30" in card and "mon-fri" in card and "on 35%" in card and "scene called Dawn" in card

    def test_the_scene_of_a_new_automation_can_be_edited_afterwards(self, ask, home, commands_instance):
        ask("homekit_automation_create", "Dawn", "06:30", "Behind Sofa: on 35%")
        params = ["Dawn", "Behind Sofa: 60%; Ceiling: on 10%"]
        assert commands_instance.refusal("homekit_scene_edit", params) == ""
        commands_instance.run("homekit_scene_edit", params)
        commands_instance.wait_for_background(timeout=FAILURE_BOUND)
        actions = home.actions[home.named("Dawn")["action_sets"][0]["id"]]
        assert {(r["accessory_id"], r["value"]) for r in actions if r["characteristic"] == "brightness"} == {
            (HUE_LAMP, "60"), (PLEJD_LAMP, "10")}

    @pytest.mark.parametrize("trigger, command, sent", [
        ("sunset-30", "create_time_automation", {"time": "sunset-30"}),
        ("last_leaves", "create_presence_automation", {"presence_event": "last_leaves", "presence_users": "home"}),
        ("button Wall Remote #2: double", "create_automation", {"accessory_id": REMOTE, "press_type": "1", "service_index": "2"}),
        ("sensor A1000001: motion_detected=true", "create_automation",
         {"accessory_id": SENSOR_A, "characteristic": "motion_detected", "trigger_value": "true"})])
    def test_every_kind_of_trigger(self, ask, home, trigger, command, sent):
        assert "Not confirmed" not in ask("homekit_automation_create", "New One", trigger, "Floor Lamp: on")
        (made, args), = home.written()
        assert made == command and args.items() >= sent.items()

    def test_an_existing_scene_can_be_run(self, ask, home):
        assert "Not confirmed" not in ask("homekit_automation_create", "Film", "arrives", "scene Movie Evening")
        assert home.written()[0][1]["scene_id"] == SCENES[1]["id"]
        assert "Adds a scene" not in ask.card.as_text()

    def test_a_sun_window_is_written_and_its_offset_said_to_be_unconfirmed(self, ask, home):
        reply = ask("homekit_automation_create", "Dusk", "18:00", "Floor Lamp: on", "", "Ceiling: power==0", "after sunset-30, before 23:00")
        args = home.written()[0][1]
        assert (args["time_after"], args["time_before"]) == (["sunset-30"], ["23:00"])
        assert "Not confirmed" not in reply and "offset is not confirmed" in reply

    @pytest.mark.parametrize("params", [
        ("Dawn", "6:30", "Floor Lamp: on"), ("Dawn", "06:30", "Floor Lamp: 500%"), ("Dawn", "06:30", "Climate Sensor T1: on"),
        ("Dawn", "06:30", "No Such Thing: on"), ("weekday morning", "06:30", "Floor Lamp: on"),
        ("Movie Evening", "06:30", "Floor Lamp: on"), ("Dawn", "06:30", "scene Nowhere"), ("Dawn", "first_arrives me", "Floor Lamp: on"),
        ("Dawn", "06:30", "Radiator: target_temperature=35"), ("Dawn", "06:30")])
    def test_what_cannot_be_is_refused_without_a_card_or_a_write(self, ask, home, params):
        assert ask("homekit_automation_create", *params)
        assert ask.card is None and not home.written()

    def test_an_objection_of_the_dry_run_stops_it(self, ask, home, app):
        app.replies["create_time_automation"] = lambda args: ok({"dry_run": True, "action_count": 1, "warnings": ["2 services match"]})
        assert "2 services match" in ask("homekit_automation_create", "Dawn", "06:30", "Floor Lamp: on")
        assert ask.card is None and not home.written()


class TestNotConfirmed:
    def test_actions_that_read_back_different_are_not_a_success(self, ask, home, app):
        def dimmer(args):
            answer = home.create(args)
            if args.get("dry_run") != "true":
                next(reversed(home.actions.values()))[-1]["value"] = "1"
            return answer
        app.replies["create_time_automation"] = dimmer
        reply = ask("homekit_automation_create", "Dawn", "06:30", "Floor Lamp: 40%")
        assert reply.startswith("Not confirmed")

    def test_an_error_on_the_write_is_not_a_success_and_the_read_back_tells_what_is_there(self, ask, home, app):
        app.replies["edit_automation"] = lambda args: ok({"dry_run": True}) if args.get("dry_run") else fail("the hub is away")
        reply = ask("homekit_automation_edit", "Weekday Morning", "", "07:00")
        assert reply.startswith("Not confirmed") and "the hub is away" in reply and "06:30" in reply

    def test_a_write_that_cannot_be_read_back_is_not_a_success(self, ask, home, app):
        def then_gone(args):
            app.replies["get_automation"] = fail("still loading")
            return home.enable(args)
        app.replies["enable_automation"] = then_gone
        reply = ask("homekit_automation_enable", "Weekday Morning", "off")
        assert reply.startswith("Not confirmed") and "still loading" in reply

    def test_an_edit_that_changed_something_else_too_is_not_a_success(self, ask, home, app):
        def forgetful(args):
            answer = home.edit(args)
            if args.get("dry_run") != "true":
                home.automations[MORNING]["conditions"] = []
            return answer
        app.replies["edit_automation"] = forgetful
        reply = ask("homekit_automation_edit", "Weekday Morning", "", "07:00")
        assert reply.startswith("Not confirmed") and "weekdays" in reply


class TestEdit:
    def test_only_what_is_given_is_sent_and_the_card_has_before_and_after(self, ask, home):
        assert "confirmed" in ask("homekit_automation_edit", "Weekday Morning", "Early", "06:45", "sat,sun", "Floor Lamp: power==0", "", "5m")
        (_, args), = home.written()
        assert args == {"id": MORNING, "new_name": "Early", "time": "06:45", "weekdays": [1, 7], "duration_seconds": "300",
                        "conditions": [{"accessory": FLOOR_LAMP, "property": "power", "value": "0", "operator": "=="}]}
        card = ask.card.as_text()
        assert "06:30 → 06:45" in card and "mon-fri → sat,sun" in card and "none → 5m" in card

    def test_none_clears(self, ask, home):
        assert "Not confirmed" not in ask("homekit_automation_edit", "Evening Light", "", "", "", "", "none", "none")
        args = home.written()[0][1]
        assert (args["time_after"], args["time_before"], args["clear_duration"]) == ([], [], "true")

    def test_a_clock_side_of_the_window_is_carried_over_and_a_sun_side_is_asked_for(self, ask, home):
        """HomeClaw replaces both sides at once and does not report the offset of a sun time."""
        reply = ask("homekit_automation_edit", "Evening Light", "", "", "", "", "before 22:00")
        assert "both sides" in reply and not home.written()
        assert "Not confirmed" not in ask("homekit_automation_edit", "Evening Light", "", "", "", "", "after sunset-15")
        args = home.written()[0][1]
        assert (args["time_after"], args["time_before"]) == (["sunset-15"], ["23:00"])

    def test_a_time_would_replace_a_button_so_it_is_refused(self, ask, home):
        assert "replace" in ask("homekit_automation_edit", "Bedside Button", "", "07:00")
        assert not home.written() and not home.dry_runs()

    def test_a_timer_automation_takes_a_name_alone(self, ask, home):
        home.automations[MORNING]["trigger_type"] = "timer"
        assert "Home app" in ask("homekit_automation_edit", "Weekday Morning", "", "", "daily")
        assert "Not confirmed" not in ask("homekit_automation_edit", "Weekday Morning", "Old Timer")

    @pytest.mark.parametrize("params", [("Weekday Morning",), ("Weekday Morning", "", "06:30"), ("Weekday Morning", "Evening Light"),
                                        ("e", "", "07:00"), ("Nowhere", "", "07:00")])
    def test_no_change_a_taken_name_and_a_name_that_fits_several_are_refused(self, ask, home, params):
        assert ask("homekit_automation_edit", *params)
        assert ask.card is None and not home.written()


class TestEnable:
    def test_off_is_sent_as_words_and_read_back(self, ask, home):
        assert "turned off" in ask("homekit_automation_enable", "Weekday Morning", "off")
        assert home.written() == [("enable_automation", {"id": MORNING, "enabled": "false"})]
        assert "on → off" in ask.card.as_text()

    def test_what_already_is_so_is_refused(self, ask, home):
        assert "already is off" in ask("homekit_automation_enable", "Bedside Button", "off")
        assert not home.written()


class TestScene:
    def test_the_whole_list_goes_back_with_only_the_change_in_it(self, ask, home):
        assert "Not confirmed" not in ask("homekit_scene_edit", "Good Night", "Floor Lamp: 45%; Ceiling: on 10%")
        rows = {(r["accessory_id"], r["characteristic"]): r["value"] for r in home.written()[0][1]["actions"]}
        assert rows == {(FLOOR_LAMP, "power"): "true", (FLOOR_LAMP, "brightness"): "45", (AWNING, "target_position"): "0",
                        (PLEJD_LAMP, "power"): "true", (PLEJD_LAMP, "brightness"): "10"}
        card = ask.card.as_text()
        assert "on 30% → on 45%" in card and "not in the scene → on 10%" in card
        assert "Bedside Button" in card and "Evening Light" in card, "every automation the scene serves"

    def test_an_accessory_is_taken_out(self, ask, home):
        assert "Not confirmed" not in ask("homekit_scene_edit", "Good Night", "Awning Roof: remove")
        assert {r["accessory_id"] for r in home.actions[GOOD_NIGHT]} == {FLOOR_LAMP}

    def test_hidden_actions_are_left_to_the_home_app(self, ask, home):
        assert "Home app" in ask("homekit_scene_edit", "Weekday Morning", "Floor Lamp: 45%")
        assert not home.written()

    def test_a_scene_whose_actions_cannot_all_be_read_is_not_written(self, ask, home):
        home.uncounted[GOOD_NIGHT] = 1
        assert "would lose" in ask("homekit_scene_edit", "Good Night", "Floor Lamp: 45%")
        assert not home.written()

    def test_a_row_the_dry_run_would_skip_stops_the_change(self, ask, home):
        """The app leaves such a row out of the new list, which deletes the action."""
        gone = "B9000001-0000-4000-8000-000000000001"
        home.actions[GOOD_NIGHT].append({"accessory": "Old Lamp", "accessory_id": gone, "characteristic": "power", "value": "1"})
        assert "not found" in ask("homekit_scene_edit", "Good Night", "Floor Lamp: 45%")
        assert ask.card is None and not home.written()

    @pytest.mark.parametrize("scene, changes", [
        ("Movie Evening", "Floor Lamp: on"), ("Good Night", "Floor Lamp: 30%"), ("Good Night", "Ceiling: remove"),
        ("Good Night", "Floor Lamp: remove; Awning Roof: remove"), ("Good Night", "Floor Lamp: 101%"), ("Nowhere", "Floor Lamp: on")])
    def test_what_cannot_be_is_refused(self, ask, home, scene, changes):
        assert ask("homekit_scene_edit", scene, changes)
        assert ask.card is None and not home.written()
