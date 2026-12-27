"""The HomeKit automations as HomeClaw lists them, made into a line each for the prompt and a
block each for `homekit_automations` — every setting exact when automations are asked for by name.

`list_automations` gives a row per automation: `trigger_type` (calendar, significant_time,
button, characteristic, presence, timer, orphaned), `event_summary` ("at 08:00 (+1 condition)",
"at sunset-45m", "Knapp single_press", "when the last person leaves"), `enabled` and the
`action_sets` it runs. `get_automation` adds `conditions` (weekdays, characteristic predicates,
each with a `summary`) and `events`. An automation made in the Home app runs a hidden action set
named by a bare UUID; `get_scene` lists its `actions` ({accessory, characteristic, value}), which
are shown per accessory and grouped by what they do. A named scene is shown by its name.

What HomeClaw cannot report is said where it is missing: an action that is no accessory setting
(counted, not listed), the offset of a sunrise/sunset time window, the people of a "selected
person" trigger, a condition it cannot decode."""
import re
from typing import Optional

from .HomeClawModel import is_uuid
from .HomeClawSettings import Devices, action_lines, revert_text, weekdays_text

WEEKDAYS = {(1, 2, 3, 4, 5, 6, 7): "daily", (2, 3, 4, 5, 6): "Mon–Fri", (1, 7): "Sat–Sun"}
HEATING_MODES = {"0": "mode off", "1": "heat", "2": "cool", "3": "auto"}
COLOUR = {"hue", "saturation", "color_temperature"}
_CONDITION_COUNT = re.compile(r"\s*\(\+\d+ conditions?\)\s*$")
_AUTO_OFF = re.compile(r"\s*\(off after [^)]*\)\s*$")
PRESSES = ("single", "double", "long")


def is_hidden(action_set: dict) -> bool:
    """An action set HomeKit made for one automation, not a scene a person named."""
    return bool(action_set.get("hidden")) or is_uuid(action_set.get("name"))


def trigger_text(automation: dict) -> str:
    """When the automation fires, in the app's words without its condition count."""
    summary = _CONDITION_COUNT.sub("", str(automation.get("event_summary") or "")).replace("_press", " press").strip()
    if not summary:
        fire_time = automation.get("fire_time")
        summary = f"at {fire_time}" if fire_time else str(automation.get("trigger_type") or "unknown trigger")
    if automation.get("trigger_type") == "orphaned":
        summary += " — orphaned: what it watched is gone, it never fires"
    return summary


def bare_trigger(automation: dict) -> str:
    """The app's summary of the trigger alone, without its auto-off and condition count."""
    return _AUTO_OFF.sub("", _CONDITION_COUNT.sub("", str(automation.get("event_summary") or automation.get("trigger_type") or "")))


def condition_text(condition: dict) -> str:
    if condition.get("type") == "weekdays":
        days = tuple(sorted(int(d) for d in condition.get("weekdays") or []))
        if days in WEEKDAYS:
            return WEEKDAYS[days]
    if condition.get("type") == "time" and condition.get("event"):
        return f"{condition.get('summary') or condition['event']} (an offset is not reported)"
    if condition.get("summary"):
        return str(condition["summary"])
    parts = [str(condition[k]) for k in ("accessory", "property", "characteristic", "operator", "value")
             if condition.get(k) not in (None, "")]
    return " ".join(parts) or str(condition.get("type") or "condition")


def value_text(characteristic: str, value) -> Optional[str]:
    value = str(value).strip()
    if characteristic == "power":
        return "on" if value.lower() in ("1", "true", "on") else "off"
    if characteristic == "brightness":
        return f"{value} %"
    if characteristic in ("target_position", "target_tilt_angle"):
        return "open" if value == "100" else "closed" if value == "0" else f"{value} % open"
    if characteristic == "target_temperature":
        return f"{value} °C"
    if characteristic in ("target_heating_cooling", "target_heating_cooling_state"):
        return HEATING_MODES.get(value, f"mode {value}")
    if characteristic == "active":
        return "on" if value == "1" else "off"
    if characteristic in COLOUR:
        return "colour"
    return f"{characteristic.replace('_', ' ')} {value}"


def _rank(part: str) -> int:
    """The order of an accessory's settings: switched or mode first, the colour last."""
    return 0 if part in ("on", "off", *HEATING_MODES.values()) else 2 if part == "colour" else 1


def actions_text(actions: list[dict]) -> str:
    """The actions of an action set, what each accessory is set to, the accessories with the
    same setting grouped: "off: A, B; on 30 %: C"."""
    per_accessory: dict[str, tuple[str, list[str]]] = {}
    for action in actions:
        key = str(action.get("accessory_id") or action.get("accessory") or "?")
        name = str(action.get("accessory") or key)
        text = value_text(str(action.get("characteristic") or ""), action.get("value"))
        _, parts = per_accessory.setdefault(key, (name, []))
        if text not in parts:
            parts.append(text)
    groups: dict[str, list[str]] = {}
    for name, parts in per_accessory.values():
        setting = "off" if "off" in parts and "on" not in parts else " ".join(sorted(parts, key=_rank))
        groups.setdefault(setting, [])
        if name not in groups[setting]:
            groups[setting].append(name)
    return "; ".join(f"{setting}: {', '.join(names)}" for setting, names in groups.items()) or "no actions"


def head(automation: dict) -> str:
    """Name, trigger and conditions: the part of an automation every listing shows."""
    conditions = [condition_text(c) for c in automation.get("conditions") or []]
    text = f"{automation.get('name') or automation.get('id')}: {trigger_text(automation)}"
    if conditions:
        text += ", " + ", ".join(conditions)
    return text + ("" if automation.get("enabled", True) else " (disabled)")


def _runs(automation: dict) -> str:
    """What the automation runs, briefly: the named scenes and the count of the other actions."""
    named = [str(s.get("name")) for s in automation.get("action_sets") or [] if not is_hidden(s)]
    count = sum(int(s.get("action_count") or 0) for s in automation.get("action_sets") or [] if is_hidden(s))
    parts = [f"scene {n}" for n in named] + ([f"{count} action{'s' if count != 1 else ''}"] if count else [])
    return ", ".join(parts) or "nothing"


def sort_key(automation: dict):
    return str(automation.get("name") or "").casefold()


def render_summary(automations: list[dict]) -> str:
    """The prompt's `## Automations` block: a line per automation."""
    if not automations:
        return ""
    lines = [f"- {head(a)} → {_runs(a)}" for a in sorted(automations, key=sort_key)]
    return "## Automations\n" + "\n".join(lines)


def unread_count(action_set: dict, actions: list[dict]) -> int:
    """The actions the app counts but does not list: those that are no accessory setting."""
    return max(0, int(action_set.get("action_count") or 0) - len(actions))


def _unread(count: int) -> str:
    return f"{count} more action{'s' if count != 1 else ''} HomeClaw cannot report — see the Home app"


def _exact_trigger(automation: dict, devices: Devices) -> str:
    """The trigger as `homekit_automation_create` takes it, where it can make one like it."""
    texts = []
    for event in automation.get("events") or []:
        label = devices.label(event) if event.get("accessory_id") else ""
        value = event.get("trigger_value")
        if event.get("trigger_type") == "button" and label:
            press = PRESSES[int(value)] if str(value) in ("0", "1", "2") else f"press {value}"
            number = f" #{event['service_index']}" if event.get("service_index") is not None else ""
            texts.append(f"button {label}{number}: {press}")
        elif event.get("type") == "characteristic" and label:
            texts.append(f"sensor {label}: {event.get('characteristic')}={value}")
        elif event.get("summary"):
            texts.append(" ".join(p for p in (label, str(event.get("characteristic") or ""), str(event["summary"])) if p))
    summary = _AUTO_OFF.sub("", trigger_text(automation))
    if automation.get("trigger_type") in ("calendar", "significant_time", "timer", "orphaned") or not texts:
        texts.insert(0, summary)
    return " or ".join(texts)


def _exact_condition(condition: dict, devices: Devices) -> str:
    if condition.get("type") == "characteristic" and condition.get("accessory_id"):
        return f"{devices.label(condition)}: {condition.get('property')}{condition.get('operator') or '=='}{condition.get('value')}"
    if condition.get("type") == "unknown":
        return f"a condition HomeClaw cannot decode ({condition.get('predicate_format') or 'no detail'})"
    return condition_text(condition)


def render_exact(automations: list[dict], scenes: dict[str, dict], devices: Devices) -> str:
    """The reply of `homekit_automations` for a name: everything the app reports of each, in the
    notation the create and edit commands read."""
    blocks = []
    for a in sorted(automations, key=sort_key):
        conditions = a.get("conditions") or []
        days = [c for c in conditions if c.get("type") == "weekdays"]
        lines = [f"{a.get('name') or a.get('id')} ({'on' if a.get('enabled', True) else 'disabled'})",
                 f"  trigger: {_exact_trigger(a, devices)}",
                 "  weekdays: " + (" and ".join(weekdays_text(sorted(int(d) for d in c.get("weekdays") or [])) for c in days) or "daily")]
        for label, kind in (("window", ("time",)), ("conditions", ("characteristic", "unknown"))):
            texts = [_exact_condition(c, devices) for c in conditions if c.get("type") in kind]
            if texts:
                lines.append(f"  {label}: " + (", " if label == "window" else "; ").join(texts))
        if a.get("duration_seconds"):
            lines.append(f"  revert: {revert_text(int(a['duration_seconds']))}")
        for action_set in a.get("action_sets") or []:
            detail = scenes.get(str(action_set.get("id")))
            lines.append("  actions, hidden (only the Home app can edit them):" if is_hidden(action_set)
                         else f"  actions of the scene {action_set.get('name')}:")
            if detail is None:
                lines.append("    could not be read")
                continue
            actions = detail.get("actions") or []
            lines += [f"    {line}" for line in action_lines(actions, devices)]
            if count := unread_count(action_set, actions):
                lines.append(f"    {_unread(count)}")
        if not a.get("action_sets"):
            lines.append("  actions: none")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def render_detail(automations: list[dict], scenes: dict[str, dict]) -> str:
    """The reply of `homekit_automations` for all of them: per automation its head and, indented,
    what it runs; `scenes` maps an action set id to its `get_scene` answer. A named scene is only named."""
    blocks = []
    for a in sorted(automations, key=sort_key):
        lines = [head(a)]
        for action_set in a.get("action_sets") or []:
            detail = scenes.get(str(action_set.get("id")))
            if not is_hidden(action_set):
                lines.append(f"  → scene {action_set.get('name')}")
            elif detail is None:
                lines.append(f"  → {action_set.get('action_count', '?')} actions")
            else:
                actions = detail.get("actions") or []
                count = unread_count(action_set, actions)
                lines.append(f"  → {actions_text(actions)}" + (f"; {_unread(count)}" if count else ""))
        if len(lines) == 1:
            lines.append("  → nothing")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)
