"""Creating and editing HomeKit automations and the scenes they run, each change planned, tried as a dry run, written and read back.

A `plan_…` method reads the app, refuses what cannot be done (Unresolved, in words for the LLM)
and returns a Plan: the request, the approval card's before and after, and how to tell from a
fresh read that it took. The command's `refuse_` hook plans and checks it, its `card_` hook plans
and shows it, and the approved command plans again and runs it, so what is written is always
built on the home as it is then.

What HomeClaw 1.0.17 does shapes the refusals. `update_scene` replaces the whole action list and
skips a row it cannot resolve with a warning, which would delete that action: a warning or a
count that is off stops the change. An automation made in the Home app runs a hidden action set
no other app can write; one made here gets a visible scene of its own name, the same object the
automation runs, which `homekit_scene_edit` can change. `enable_automation` has no dry run. The
offset of a sunrise or sunset time window is written but never read back."""
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from assistant.commands.ApprovalCard import ApprovalCard
from common.logging import info, trace
from .HomeClawAutomations import bare_trigger, is_hidden
from .HomeClawClient import HomeClawError
from .HomeClawModel import Unresolved, real_scenes
from .HomeClawSettings import (
    BUTTON, CLEAR, Devices, action_lines, grouped, merged, parse_actions, parse_conditions, parse_revert, parse_setting,
    parse_time, parse_weekdays, parse_window, plain_value, revert_text, rows_match, rows_of, setting_of, setting_text,
    split_lines, weekdays_text)

HOME_APP = "only Apple's Home app can change that"
PRESSES = {"single": 0, "double": 1, "long": 2}
PRESENCE = {("arrives", "home"): "when anyone arrives", ("leaves", "home"): "when anyone leaves",
            ("first_arrives", "home"): "when the first person arrives", ("last_leaves", "home"): "when the last person leaves",
            ("arrives", "current"): "when I arrive", ("leaves", "current"): "when I leave"}
_BUTTON_TRIGGER = re.compile(r"^(.+?)(?:\s*#(\d+))?$")
_SENSOR_VALUE = re.compile(r"^([\w-]+)\s*==?\s*(\S+)$")
_OFFSET = re.compile(r"[+-]\d+$")
_SUN_SUMMARY = re.compile(r"^at (sunrise|sunset)(?:([+-]\d+)m)?$")
OFFSET_NOTE = "HomeClaw does not report the offset of a sunrise/sunset time window, so that offset is not confirmed."


@dataclass
class Plan:
    """One change: the request, what the card shows and how the read-back is judged."""
    command: str
    args: dict
    heading: str
    fields: tuple[tuple[str, str], ...]
    done: str
    verify: Callable[[], list[str]]     # what a fresh read says is not as asked; [] when all of it is
    body: str = ""
    dry_run: bool = True
    check_answer: Callable[[dict], str] = lambda answer: ""     # what a dry run's answer says is wrong
    notes: list[str] = field(default_factory=list)

    def card(self) -> ApprovalCard:
        return ApprovalCard(source="home", label="Apple Home", heading=self.heading, fields=self.fields,
                            body="\n\n".join([self.body, *self.notes]).strip())


@dataclass
class State:
    """The parts of an automation an edit can touch, comparable between two reads."""
    name: str
    enabled: bool
    trigger: str
    weekdays: tuple[int, ...]
    window: dict[str, tuple[str, ...]]
    conditions: tuple[tuple, ...]
    revert: Optional[int]
    unread: tuple[str, ...]             # conditions HomeClaw or Keep cannot decode; an edit keeps them
    condition_text: str
    runs: tuple[str, ...]

    @classmethod
    def of(cls, detail: dict, devices: Devices) -> "State":
        weekdays: tuple[int, ...] = ()
        window: dict[str, tuple[str, ...]] = {"after": (), "before": ()}
        rows, unread = [], []
        for c in detail.get("conditions") or []:
            if c.get("type") == "weekdays":
                days = {int(d) for d in c.get("weekdays") or []}
                weekdays = tuple(sorted(days & set(weekdays) if weekdays else days))
            elif c.get("type") == "time" and c.get("relation") in window:
                window[c["relation"]] += (str(c.get("time") or c.get("event")),)
            elif c.get("type") == "characteristic" and c.get("accessory_id"):
                rows.append(c)
            else:
                unread.append(str(c.get("predicate_format") or c.get("summary") or c.get("type")))
        summary = bare_trigger(detail)
        sun = _SUN_SUMMARY.match(summary)
        trigger = (f"{sun.group(1)}{sun.group(2) or ''}" if sun
                   else str(detail.get("fire_time")) if detail.get("trigger_type") == "calendar" else summary)
        events = sorted(f"{e.get('accessory_id')} {e.get('characteristic')} {e.get('service_index')} "
                        f"{e.get('trigger_value')} {e.get('summary')}" for e in detail.get("events") or [])
        if events and not is_timed(detail):
            trigger += " | " + " | ".join(events)
        return cls(name=str(detail.get("name") or ""), enabled=detail.get("enabled", True) is not False, trigger=trigger,
                   weekdays=() if len(weekdays) == 7 else weekdays, window=window,
                   conditions=condition_keys(rows), revert=detail.get("duration_seconds") or None,
                   unread=tuple(sorted(unread)), condition_text=conditions_text(rows, devices),
                   runs=tuple(sorted(str(s.get("id")) for s in detail.get("action_sets") or [])))


def is_timed(detail: dict) -> bool:
    return detail.get("trigger_type") in ("calendar", "significant_time")


def condition_keys(rows: list[dict]) -> tuple[tuple, ...]:
    return tuple(sorted((str(r.get("accessory_id") or "").upper(), str(r.get("property")), str(r.get("operator") or "=="),
                         plain_value(r.get("value")), str(r.get("service_id") or "").upper()) for r in rows))


def conditions_text(rows: list[dict], devices: Devices) -> str:
    return "; ".join(f"{devices.label(r)}: {r.get('property')}{r.get('operator') or '=='}{r.get('value')}" for r in rows) or CLEAR


def window_text(window: dict[str, tuple[str, ...]]) -> str:
    return ", ".join(f"{relation} {value}" for relation in ("after", "before") for value in window[relation]) or CLEAR


def without_offsets(window: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    return {relation: tuple(sorted(_OFFSET.sub("", v) for v in values)) for relation, values in window.items()}


def is_sun(value: Optional[str]) -> bool:
    return bool(value) and value.startswith("sun")


class HomeClawEditor:
    """Plans, checks and runs the changes; `client` reads and dry-runs, `writer` waits longer."""

    def __init__(self, client, writer, temperatures: tuple[float, float]):
        self.client = client
        self.writer = writer
        self.temperatures = temperatures

    # --- reading ----------------------------------------------------------------------------------

    @staticmethod
    def _list(data, key: str) -> list[dict]:
        return list((data.get(key) if isinstance(data, dict) else data) or [])

    def _devices(self) -> Devices:
        return Devices(self._list(self.client.call("list_accessories"), "accessories"))

    def _rows(self) -> list[dict]:
        return self._list(self.client.call("list_automations"), "automations")

    def _scenes(self) -> list[dict]:
        """The scenes a person sees; the hidden action sets of the Home app's automations are not."""
        return [s for s in real_scenes(self._list(self.client.call("list_scenes"), "scenes")) if not s.get("hidden")]

    def _detail(self, row: dict) -> dict:
        return {**row, **(self.client.call("get_automation", id=row["id"]) or {})}

    @staticmethod
    def _one(rows: list[dict], wanted: str, what: str) -> dict:
        text = str(wanted or "").strip().casefold()
        if not text:
            raise Unresolved(f"Name the {what}.")
        exact = [r for r in rows if text in (str(r.get("name") or "").casefold(), str(r.get("id") or "").casefold())]
        hits = exact or [r for r in rows if text in str(r.get("name") or "").casefold()]
        if len(hits) == 1:
            return hits[0]
        names = ", ".join(sorted(str(r.get("name")) for r in hits or rows))
        raise Unresolved(f"Several {what}s fit '{wanted}': {names}" if hits else f"No {what} called '{wanted}'; there are: {names}")

    @staticmethod
    def _free_name(name: str, automations: list[dict], scenes: list[dict]):
        taken = name.casefold()
        if any(str(a.get("name") or "").casefold() == taken for a in automations):
            raise Unresolved(f"There already is an automation called '{name}'; pick another name.")
        if any(str(s.get("name") or "").casefold() == taken for s in scenes):
            raise Unresolved(f"There already is a scene called '{name}', and an automation with its own actions gets a "
                             f"scene of its name; pick another name, or run that scene.")

    # --- running ----------------------------------------------------------------------------------

    def check(self, plan: Plan):
        """The dry run, where HomeClaw has one; raises Unresolved with what stands in the way."""
        if not plan.dry_run:
            trace(f"HomeClaw: {plan.command} has no dry run")
            return
        answer = self.client.call(plan.command, **plan.args, dry_run="true")
        answer = answer if isinstance(answer, dict) else {}
        if answer.get("dry_run") is not True:
            raise Unresolved(f"HomeClaw did not answer {plan.command} as a dry run; nothing more was sent. "
                             f"Check the home: the change may have been made.")
        problem = "; ".join(str(w) for w in answer.get("warnings") or []) or plan.check_answer(answer)
        if problem:
            raise Unresolved(f"HomeClaw's dry run objects, nothing was changed: {problem}")
        trace(f"HomeClaw: dry run of {plan.command} passed")

    def run(self, plan: Plan) -> str:
        """Checks, writes and reads back. Success is only what the read-back shows."""
        self.check(plan)
        problems = []
        try:
            answer = self.writer.call(plan.command, **plan.args)
            problems += [f"HomeClaw warned: {w}" for w in (answer or {}).get("warnings") or []] if isinstance(answer, dict) else []
        except HomeClawError as e:
            problems.append(f"HomeClaw answered: {e}")
        try:
            wrong = plan.verify()
            seen = "The read-back shows: " + "; ".join(wrong) + "." if wrong else "The read-back shows it as asked."
        except HomeClawError as e:
            wrong = [str(e)]
            seen = f"It could not be read back: {e}."
        if problems or wrong:
            info(f"HomeClaw: {plan.command} not confirmed: {problems + wrong}")
            return (f"Not confirmed. {' '.join(p.rstrip('.') + '.' for p in problems)} {seen} "
                    f"Look at the home before trying again.").replace("  ", " ")
        info(f"HomeClaw: {plan.command} done and read back")
        return " ".join([plan.done, "Read back and confirmed.", *plan.notes])

    # --- creating ---------------------------------------------------------------------------------

    def plan_create(self, name: str, trigger: str, actions: str, weekdays: str = "", conditions: str = "",
                    window: str = "", revert: str = "") -> Plan:
        name = name.strip()
        if not name or not trigger.strip() or not actions.strip():
            raise Unresolved("An automation needs a name, a trigger and actions.")
        devices, automations, scenes = self._devices(), self._rows(), self._scenes()
        days = parse_weekdays(weekdays) if weekdays.strip() else []
        sides = {k: v for k, v in (parse_window(window) if window.strip() else {}).items() if v}
        condition_rows = parse_conditions(conditions, devices) if conditions.strip() else []
        seconds = parse_revert(revert) if revert.strip() else None
        command, args, shown, triggered = self._trigger(trigger, devices)

        scene, rows = None, []
        if match := re.match(r"^scene\s+(.+)$", actions.strip(), re.I | re.S):
            if ":" not in match.group(1) or any(match.group(1).strip().casefold() == s["name"].casefold() for s in scenes):
                scene = self._one(scenes, match.group(1).strip().strip('"'), "scene")
        self._free_name(name, automations, [] if scene else scenes)
        if scene:
            args["scene_id"], does = scene["id"], f"runs the scene {scene['name']}"
        else:
            rows = parse_actions(actions, devices, self.temperatures)
            args["actions"] = [self._row(r, "accessory", "property") for r in rows]
            does = "\n".join(action_lines(rows, devices))
        args.update(name=name, weekdays=days or None, duration_seconds=str(seconds) if seconds else None,
                    conditions=[self._row(r, "accessory", "property") for r in condition_rows] or None,
                    time_after=[sides["after"]] if sides.get("after") else None,
                    time_before=[sides["before"]] if sides.get("before") else None)
        asked_window = {k: (sides[k],) if k in sides else () for k in ("after", "before")}

        def verify() -> list[str]:
            made = [a for a in self._rows() if str(a.get("name") or "").casefold() == name.casefold()]
            if len(made) != 1:
                return [f"{len(made)} automations called '{name}'"]
            detail = self._detail(made[0])
            state = State.of(detail, devices)
            wrong = [] if triggered(detail) else [f"the trigger is {bare_trigger(detail)}"]
            wrong += self._differences(state, name=name, enabled=True, weekdays=tuple(days), window=asked_window,
                                       conditions=condition_keys(condition_rows), revert=seconds)
            wrong += [f"a condition it was not asked for: {c}" for c in state.unread]
            sets = detail.get("action_sets") or []
            if len(sets) != 1:
                return wrong + [f"it runs {len(sets)} scenes"]
            if scene:
                return wrong if sets[0].get("id") == scene["id"] else wrong + [f"it runs {sets[0].get('name')}"]
            if is_hidden(sets[0]):
                wrong.append(f"its actions are hidden: {HOME_APP}")
            if not self._actions_are(sets[0]["id"], rows, sets[0].get("action_count")):
                wrong.append("its actions are not the ones asked for")
            return wrong

        def counted(answer: dict) -> str:
            return "" if scene or answer.get("action_count") == len(rows) else \
                f"it took {answer.get('action_count')} of {len(rows)} settings"

        notes = [] if scene else [f"Adds a scene called {name} to the Home app: the automation runs it, and it holds these lamps."]
        if any(is_sun(v) for v in sides.values()):
            notes.append(OFFSET_NOTE)
        fields = (("Runs", shown), ("Days", weekdays_text(days)), ("Only", window_text(asked_window)),
                  ("If", conditions_text(condition_rows, devices)), ("Taken back after", revert_text(seconds)))
        return Plan(command=command, args=args, heading=f"New automation: {name}", body=does, check_answer=counted,
                    fields=tuple(f for f in fields if f[1] != CLEAR), verify=verify, notes=notes,
                    done=f"The automation {name} is created and on.")

    @staticmethod
    def _row(row: dict, accessory_key: str, characteristic_key: str) -> dict:
        """A row as a request takes it: the UUID alone, so HomeClaw never falls back on a name."""
        sent = {accessory_key: row["accessory_id"], characteristic_key: row.get("characteristic") or row.get("property"),
                "value": str(row["value"]), "operator": row.get("operator"), "service_id": row.get("service_id")}
        return {k: v for k, v in sent.items() if v}

    def _trigger(self, text: str, devices: Devices) -> tuple[str, dict, str, Callable[[dict], bool]]:
        """(command, its trigger args, the trigger in words, whether a read automation has it)."""
        text = text.strip()
        word, _, rest = text.partition(" ")
        word = word.lower().replace("-", "_")
        if (word, "home") in PRESENCE:
            who = rest.strip().lower() or "anyone"
            if who not in ("anyone", "me"):
                raise Unresolved(f"Presence is of anyone or me, not '{rest}'; other people are picked in the Home app: {HOME_APP}")
            users = "current" if who == "me" else "home"
            if (word, users) not in PRESENCE:
                raise Unresolved(f"{word} counts everyone in the home; only arrives and leaves can be of me")
            shown = PRESENCE[word, users]
            return ("create_presence_automation", {"presence_event": word, "presence_users": users}, shown,
                    lambda d: d.get("trigger_type") == "presence" and bare_trigger(d) == shown)
        if word in ("button", "sensor") and rest:
            name, colon, value = rest.rpartition(":")
            if not colon:
                raise Unresolved("Expected 'button NAME #2: single|double|long' or 'sensor NAME: characteristic=value'")
            return self._button(name, value, devices) if word == "button" else self._sensor(name, value, devices)
        time = parse_time(text)

        def fires(detail: dict) -> bool:
            return is_timed(detail) and not detail.get("events") and State.of(detail, devices).trigger == time
        return "create_time_automation", {"time": time}, f"at {time}", fires

    @staticmethod
    def _events(detail: dict, accessory_id: str) -> list[dict]:
        """The automation's one event, when it is of that accessory."""
        events = detail.get("events") or []
        return events if len(events) == 1 and str(events[0].get("accessory_id") or "").upper() == accessory_id else []

    def _button(self, name: str, press: str, devices: Devices):
        press = press.strip().lower()
        if press not in PRESSES:
            raise Unresolved(f"A press is single, double or long, not '{press}'")
        match = _BUTTON_TRIGGER.match(name.strip())
        target, number = devices.resolve(match.group(1)).target, match.group(2)

        def pressed(detail: dict) -> bool:
            return any(e.get("trigger_type") == "button" and plain_value(e.get("trigger_value")) == str(PRESSES[press])
                       and (number is None or str(e.get("service_index")) == number) for e in self._events(detail, target.id))
        return ("create_automation", {"accessory_id": target.id, "press_type": str(PRESSES[press]), "service_index": number},
                f"{target.label}{f' button {number}' if number else ''}, {press} press", pressed)

    def _sensor(self, name: str, value: str, devices: Devices):
        match = _SENSOR_VALUE.match(value.strip())
        if not match:
            raise Unresolved(f"A sensor trigger is characteristic=value, not '{value.strip()}'; a threshold is set in the Home app")
        target = devices.resolve(name).target
        if target.kind == BUTTON:
            raise Unresolved(f"{target.label} is a button: use 'button {name.strip()}: single'")
        characteristic, wanted = match.group(1).lower(), match.group(2)

        def changed(detail: dict) -> bool:
            return any(e.get("type") == "characteristic" and e.get("characteristic") == characteristic
                       and plain_value(e.get("trigger_value")) == plain_value(wanted) for e in self._events(detail, target.id))
        return ("create_automation", {"accessory_id": target.id, "characteristic": characteristic, "trigger_value": wanted},
                f"{target.label} {characteristic} = {wanted}", changed)

    @staticmethod
    def _differences(state: State, **wanted) -> list[str]:
        """The fields of a read automation that are not as wanted; a window without its offsets."""
        wrong = []
        for key, value in wanted.items():
            found = getattr(state, key)
            if key == "window":
                value, found = without_offsets(value), without_offsets(found)
            if found != value:
                wrong.append(f"{key} is {state.condition_text if key == 'conditions' else found}")
        return wrong

    def _actions_are(self, scene_id: str, rows: list[dict], count: Optional[int]) -> bool:
        found = (self.client.call("get_scene", id=scene_id) or {}).get("actions") or []
        return rows_match(rows, found) and count in (None, len(rows))

    # --- editing ----------------------------------------------------------------------------------

    def plan_edit(self, wanted: str, new_name: str = "", time: str = "", weekdays: str = "", conditions: str = "",
                  window: str = "", revert: str = "") -> Plan:
        new_name = new_name.strip()
        asked = {"time": time, "weekdays": weekdays, "conditions": conditions, "window": window, "revert": revert}
        asked = {k: v.strip() for k, v in asked.items() if v.strip()}
        if not asked and not new_name:
            raise Unresolved("Nothing to change: give a new name, time, weekdays, conditions, window or revert.")
        devices, automations = self._devices(), self._rows()
        row = self._one(automations, wanted, "automation")
        detail = self._detail(row)
        before = State.of(detail, devices)
        if asked and detail.get("trigger_type") == "timer":
            raise Unresolved(f"{before.name} is an old timer automation: here only its name can change, {HOME_APP} otherwise. "
                             f"A new automation can replace it.")
        args: dict = {"id": row["id"]}
        after: dict = {}
        fields: list[tuple[str, str]] = []

        def change(label: str, key: str, value, old: str, new: str):
            after[key] = value
            if old != new:
                fields.append((label, f"{old} → {new}"))

        if new_name:
            if new_name.casefold() != before.name.casefold():
                self._free_name(new_name, automations, [])
            args["new_name"] = new_name
            change("Name", "name", new_name, before.name, new_name)
        if "time" in asked:
            if not is_timed(detail) or detail.get("events"):
                raise Unresolved(f"{before.name} does not run at a time alone but {bare_trigger(detail)}: a time would replace that "
                                 f"trigger. Create a new automation instead.")
            args["time"] = parse_time(asked["time"])
            change("Runs at", "trigger", args["time"], before.trigger, args["time"])
        if "weekdays" in asked:
            args["weekdays"] = parse_weekdays(asked["weekdays"])
            change("Days", "weekdays", tuple(args["weekdays"]), weekdays_text(before.weekdays), weekdays_text(args["weekdays"]))
        if "conditions" in asked:
            rows = parse_conditions(asked["conditions"], devices)
            args["conditions"] = [self._row(r, "accessory", "property") for r in rows]
            keys = condition_keys(rows)
            change("If", "conditions", keys, before.condition_text,
                   before.condition_text if keys == before.conditions else conditions_text(rows, devices))
        notes = []
        if "window" in asked:
            new_window = self._new_window(parse_window(asked["window"]), before)
            args["time_after"], args["time_before"] = list(new_window["after"]), list(new_window["before"])
            old, new = window_text(before.window), window_text(new_window)
            if any(is_sun(v) for values in before.window.values() for v in values):
                old += " (offset unknown)"
            change("Only", "window", new_window, old, new)
            if any(is_sun(v) for values in new_window.values() for v in values):
                notes.append(OFFSET_NOTE)
        if "revert" in asked:
            seconds = parse_revert(asked["revert"])
            args.update({"duration_seconds": str(seconds)} if seconds else {"clear_duration": "true"})
            change("Taken back after", "revert", seconds, revert_text(before.revert), revert_text(seconds))
        if not fields:
            raise Unresolved(f"{before.name} already is as asked; nothing to change.")

        def verify() -> list[str]:
            now = State.of(self._detail(row), devices)
            keep = {k: getattr(before, k) for k in ("name", "enabled", "trigger", "weekdays", "window", "conditions", "revert",
                                                    "unread", "runs")}
            return self._differences(now, **{**keep, **after})

        return Plan(command="edit_automation", args=args, heading=f"Change automation: {before.name}", fields=tuple(fields),
                    verify=verify, notes=notes, done=f"{before.name} is changed: " + "; ".join(f"{k}: {v}" for k, v in fields) + ".")

    @staticmethod
    def _new_window(sides: dict[str, Optional[str]], before: State) -> dict[str, tuple[str, ...]]:
        """Both sides of the window, which HomeClaw replaces together: a side the edit does not
        name is carried over, and refused when its offset cannot be read."""
        new = {}
        for relation, values in before.window.items():
            if relation in sides:
                new[relation] = (sides[relation],) if sides[relation] else ()
            elif any(is_sun(v) for v in values):
                raise Unresolved(f"The window also has '{relation} {', '.join(values)}', whose offset HomeClaw does not report. "
                                 f"Give both sides (or '{relation} none').")
            else:
                new[relation] = values
        return new

    def plan_enable(self, wanted: str, on: bool) -> Plan:
        row = self._one(self._rows(), wanted, "automation")
        words = {True: "on", False: "off"}
        if (row.get("enabled", True) is not False) == on:
            raise Unresolved(f"{row['name']} already is {words[on]}.")

        def verify() -> list[str]:
            now = self._detail(row).get("enabled")
            return [] if now is on else [f"it is {words.get(now, 'in an unknown state')}"]

        return Plan(command="enable_automation", args={"id": row["id"], "enabled": "true" if on else "false"}, dry_run=False,
                    heading=f"Turn automation {words[on]}: {row['name']}", fields=(("Automation", f"{words[not on]} → {words[on]}"),),
                    verify=verify, done=f"{row['name']} is turned {words[on]}.")

    # --- scenes -----------------------------------------------------------------------------------

    def plan_scene(self, wanted: str, changes: str) -> Plan:
        automations = self._rows()
        scene = self._scene_of(wanted, automations)
        devices = self._devices()
        rows = (self.client.call("get_scene", id=scene["id"]) or {}).get("actions") or []
        total = scene.get("action_count")
        if total not in (None, len(rows)):
            raise Unresolved(f"The scene {scene['name']} has {total - len(rows)} action(s) HomeClaw cannot read and would lose: {HOME_APP}.")
        if any(not r.get("accessory_id") for r in rows):
            raise Unresolved(f"The scene {scene['name']} holds an accessory that is gone, which a change would lose: {HOME_APP}.")
        groups = grouped(rows)
        shown, seen = [], set()
        for name, setting in split_lines(changes):
            place = devices.resolve(name)
            of_accessory = [k for k in groups if k[0] == place.target.id]
            key = place.key if place.service_id or len(of_accessory) != 1 else of_accessory[0]
            if not place.service_id and len(of_accessory) > 1:
                raise Unresolved(f"{place.target.label} is in the scene once per channel; use one of these: "
                                 + "; ".join(devices.label(groups[k][0]) for k in of_accessory))
            if key in seen:
                raise Unresolved(f"{place.target.label} is changed twice")
            seen.add(key)
            old = setting_of(groups.get(key) or [])
            label = place.target.label
            if setting.lower() == "remove":
                if not old:
                    raise Unresolved(f"{label} is not in the scene {scene['name']}.")
                del groups[key]
                shown.append(f"{label}: {setting_text(old)} → no longer in the scene")
                continue
            new = merged(old, parse_setting(setting, place.target.kind, self.temperatures))
            if {k: plain_value(v) for k, v in new.items()} == {k: plain_value(v) for k, v in old.items()}:
                continue
            by_characteristic = {r["characteristic"]: r for r in rows_of(place, new)}
            groups[key] = [{**by_characteristic[c], **({"service_id": key[1]} if key[1] else {})} for c in new]
            shown.append(f"{label}: {setting_text(old) or 'not in the scene'} → {setting_text(new)}")
        if not shown:
            raise Unresolved(f"The scene {scene['name']} already is as asked; nothing to change.")
        result = [r for group in groups.values() for r in group]
        if not result:
            raise Unresolved(f"That would leave the scene {scene['name']} empty; turn its automation off instead.")
        rest = len(groups) - sum(1 for k in seen if k in groups)
        users = [str(a["name"]) for a in automations if any(s.get("id") == scene["id"] for s in a.get("action_sets") or [])]

        def counted(answer: dict) -> str:
            if answer.get("existing_action_count") not in (None, len(rows)):
                return f"the scene holds {answer['existing_action_count']} actions, {len(rows)} were read"
            return "" if answer.get("resolved_actions") == len(result) else \
                f"it took {answer.get('resolved_actions')} of {len(result)} settings"

        def verify() -> list[str]:
            now = next((s for s in self._scenes() if s["id"] == scene["id"]), None)
            if now is None:
                return ["the scene is gone"]
            return [] if self._actions_are(scene["id"], result, now.get("action_count")) else ["its actions are not the ones asked for"]

        fields = (("Run by", ", ".join(users)),) + ((("Unchanged", f"{rest} other accessories"),) if rest else ())
        return Plan(command="update_scene", args={"id": scene["id"], "actions": [self._row(r, "accessory_id", "characteristic") for r in result]},
                    heading=f"Change scene: {scene['name']}", fields=fields, body="\n".join(shown), check_answer=counted, verify=verify,
                    done=f"The scene {scene['name']} is changed: " + "; ".join(shown) + ".")

    def _scene_of(self, wanted: str, automations: list[dict]) -> dict:
        """The visible scene an automation runs, by its own name or the automation's."""
        scenes = {s["id"]: s for s in self._scenes()}
        text = str(wanted or "").strip().strip('"').casefold()
        run = {s["id"] for a in automations for s in a.get("action_sets") or [] if s.get("id") in scenes}
        named = [s for s in scenes.values() if text in (s["name"].casefold(), s["id"].casefold())]
        if len(named) == 1:
            if named[0]["id"] not in run:
                raise Unresolved(f"No automation runs the scene {named[0]['name']}; only scenes automations run can be edited here.")
            return named[0]
        if named or not text:
            raise Unresolved(f"Several scenes are called '{wanted}'." if named else "Name the scene.")
        owners = [a for a in automations if text in (str(a.get("name") or "").casefold(), str(a.get("id") or "").casefold())]
        if len(owners) == 1:
            sets = owners[0].get("action_sets") or []
            visible = [scenes[s["id"]] for s in sets if s.get("id") in scenes]
            if len(visible) == 1:
                return visible[0]
            if not visible:
                raise Unresolved(f"The actions of {owners[0]['name']} are hidden: {HOME_APP}. A new automation with the same "
                                 f"actions can replace it, and stays editable.")
            raise Unresolved(f"{owners[0]['name']} runs several scenes, name one: {', '.join(s['name'] for s in visible)}")
        raise Unresolved(f"No scene or automation called '{wanted}'; the scenes automations run are: "
                         + (", ".join(sorted(scenes[i]["name"] for i in run)) or "none"))
