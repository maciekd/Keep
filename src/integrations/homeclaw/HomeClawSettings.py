"""The words the assistant writes and reads for HomeKit automations and scenes, turned into HomeClaw's rows and back.

One notation both ways, so what `homekit_automations` prints for one automation can be handed to
`homekit_automation_create` unchanged: an accessory line is `Name [Room] (REF): on 30%`, where
`N%` is power on plus brightness, and any other setting is `characteristic=value`. HomeClaw's
dry run checks that a characteristic exists but not the range of a value (it takes a brightness
of 500), so the ranges are checked here. A row on an accessory with several services of a kind
carries the service in its ref, `REF/service-uuid`."""
import re
from dataclasses import dataclass
from typing import Iterable, Optional

from .HomeClawModel import COVER, SKIPPED, Index, Target, Unresolved, build_targets

BUTTON = "programmable_switch"
DAY_NAMES = ("Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat")       # HomeKit counts from 1 = Sunday
CLEAR = "none"
RANGES = {"brightness": (0, 100), "saturation": (0, 100), "target_position": (0, 100), "hue": (0, 360)}
COLOUR = {"hue", "saturation", "color_temperature"}
MAX_REVERT_SECONDS = 86400
MAX_OFFSET_MINUTES = 1440
_TRUE, _FALSE = {"true", "on", "yes"}, {"false", "off", "no"}
_CLOCK = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
_SUN = re.compile(r"^(sunrise|sunset)(?:([+-])(\d{1,4})(?:m|min)?)?$")
_REVERT = re.compile(r"^(\d+)\s*(s|m|min|h)$")
_REVERT_SECONDS = {"s": 1, "m": 60, "min": 60, "h": 3600}
_WINDOW = re.compile(r"\b(after|before)\s+(.+?)(?=\s*,?\s*\b(?:after|before)\b|$)")
_REF = r"([0-9a-f]{8}[0-9a-f-]*)(?:/([0-9a-f-]{36}))?"
_REF_AT_END = re.compile(rf"\({_REF}\)\s*$", re.I)
_BARE_REF = re.compile(rf"^\[?{_REF}\]?$", re.I)
_COMPARISON = re.compile(r"^([\w-]+)\s*(==|!=|<=|>=|<|>|=)\s*(\S+)$")
_CHARACTERISTIC = re.compile(r"^([\w-]+)=(\S+)$")


@dataclass(frozen=True)
class Place:
    """An accessory a line names, and the one service of it where it has several of a kind."""
    target: Target
    service_id: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return self.target.id, self.service_id


class Devices:
    """Every accessory of the home but the bridges — Hue and Plejd included, which the prompt
    section leaves out — for resolving what an automation or a scene line names."""

    def __init__(self, accessories: list[dict]):
        targets = build_targets([a for a in accessories if a.get("category") not in SKIPPED], {})
        for a in accessories:
            if a.get("category") == BUTTON:
                uid = str(a.get("id") or "").upper()
                targets.append(Target(id=uid, name=str(a.get("name") or uid), room=str(a.get("room") or ""), kind=BUTTON))
        self.index = Index(targets)
        self._by_id = {t.id: t for t in targets}

    def find(self, accessory_id) -> Optional[Target]:
        return self._by_id.get(str(accessory_id or "").upper())

    def label(self, row: dict) -> str:
        """`Name [Room] (REF)` of a row HomeClaw answered, the full UUID where it lists no such accessory."""
        uid = str(row.get("accessory_id") or "").upper()
        target = self.find(uid)
        name = target.label if target else str(row.get("accessory") or "an accessory HomeClaw no longer lists")
        ref = self.index.ref(target) if target else uid
        service = str(row.get("service_id") or "").upper()
        return f"{name} ({ref}{'/' + service if service else ''})" if ref else name

    def resolve(self, text: str) -> Place:
        text = text.strip()
        if match := _REF_AT_END.search(text) or _BARE_REF.match(text):
            wanted, service = match.group(1).upper(), (match.group(2) or "").upper()
            hits = [t for t in self.index.targets if t.id.startswith(wanted)]
            if len(hits) == 1:
                return Place(hits[0], service)
            if hits:
                raise Unresolved(f"'{wanted}' fits several — use the ref of one: {self._list(hits)}")
            if _REF_AT_END.search(text):
                raise Unresolved(f"No accessory with the ref {wanted} in HomeClaw.")
        hits = Index._by_name(self.index.targets, text)
        if len(hits) == 1:
            return Place(hits[0])
        if hits:
            raise Unresolved(f"Several accessories are called '{text}' — use the ref of one: {self._list(hits)}")
        words = [w for w in re.split(r"\W+", text.lower()) if len(w) > 2]
        near = [t for t in self.index.targets if any(w in t.label.lower() for w in words)][:8]
        raise Unresolved(f"No accessory called '{text}' in HomeClaw" + (f" — close to it: {self._list(near)}" if near else "."))

    def _list(self, targets: Iterable[Target]) -> str:
        return "; ".join(f"{t.label} = {self.index.ref(t)}" for t in targets)


# --- reading what the assistant wrote -------------------------------------------------------------

def parse_time(text: str) -> str:
    """HomeClaw's form of a time of day: `06:30`, `sunset`, `sunrise+15`."""
    compact = re.sub(r"\s+", "", text.lower().replace("−", "-").replace("–", "-"))
    if _CLOCK.match(compact):
        return compact
    if match := _SUN.match(compact):
        event, sign, minutes = match.group(1), match.group(2), int(match.group(3) or 0)
        if minutes > MAX_OFFSET_MINUTES:
            raise Unresolved(f"An offset is at most {MAX_OFFSET_MINUTES} minutes, not {minutes}")
        return f"{event}{sign}{minutes}" if minutes else event
    raise Unresolved(f"Not a time: '{text}' — use HH:MM (06:30), sunrise, sunset or an offset in minutes (sunset-30)")


def parse_weekdays(text: str) -> list[int]:
    """1 = Sunday … 7 = Saturday, sorted; [] for every day."""
    names = [d.lower() for d in DAY_NAMES]
    text = text.lower().replace("–", "-").strip()
    if text in (CLEAR, "daily", "every day", "all"):
        return []
    days: set[int] = set()
    for part in (p for p in re.split(r"[,\s]+", text) if p):
        ends = [e[:3] for e in part.split("-")]
        if len(ends) > 2 or any(e not in names for e in ends):
            raise Unresolved(f"Not weekdays: '{text}' — use mon-fri, sat,sun or daily")
        first, last = names.index(ends[0]), names.index(ends[-1])
        days |= {(first + step) % 7 + 1 for step in range((last - first) % 7 + 1)}
    return [] if len(days) == 7 else sorted(days)


def parse_window(text: str) -> dict[str, Optional[str]]:
    """{"after": time or None, "before": …}: the sides the text names, None for one it clears."""
    text = text.strip().lower()
    if text == CLEAR:
        return {"after": None, "before": None}
    sides: dict[str, Optional[str]] = {}
    for relation, value in _WINDOW.findall(text):
        if relation in sides:
            raise Unresolved(f"The time window names '{relation}' twice: '{text}'")
        value = value.strip(" ,")
        sides[relation] = None if value == CLEAR else parse_time(value)
    if not sides or _WINDOW.sub("", text).strip(" ,"):
        raise Unresolved(f"Not a time window: '{text}' — use after sunset-30, before 23:00, both, or none")
    return sides


def parse_revert(text: str) -> Optional[int]:
    """The seconds after which HomeKit takes the actions back; None clears it."""
    text = text.strip().lower()
    if text == CLEAR:
        return None
    match = _REVERT.match(text)
    seconds = int(match.group(1)) * _REVERT_SECONDS[match.group(2)] if match else 0
    if not 1 <= seconds <= MAX_REVERT_SECONDS:
        raise Unresolved(f"Not an auto-revert time: '{text}' — use 90s, 10m or 2h, at most 24h, or none")
    return seconds


def _number(text: str) -> Optional[float]:
    try:
        return float(str(text).replace(",", ".").replace("°C", "").rstrip("%").strip())
    except ValueError:
        return None


def _checked(characteristic: str, value: str, temperatures: tuple[float, float]) -> str:
    """The value as HomeClaw takes it, or the refusal it would not give."""
    if value.lower() in _TRUE | _FALSE:
        if characteristic in RANGES or characteristic == "target_temperature":
            raise Unresolved(f"{characteristic} takes a number, not '{value}'")
        return "true" if value.lower() in _TRUE else "false"
    low, high = temperatures if characteristic == "target_temperature" else RANGES.get(characteristic, (None, None))
    if low is None:
        return value
    number = _number(value)
    if number is None or not low <= number <= high:
        raise Unresolved(f"{characteristic} is {low:g}–{high:g}, not '{value}'")
    return f"{number:g}"


def parse_setting(text: str, kind: str, temperatures: tuple[float, float]) -> dict[str, str]:
    """characteristic → value of `on`, `off`, `on 40%`, `40%`, `open`, `characteristic=value …`."""
    out: dict[str, str] = {}

    def put(characteristic: str, value: str):
        if out.get(characteristic, value) != value:
            raise Unresolved(f"'{text}' sets {characteristic} twice")
        out[characteristic] = value

    for token in re.sub(r"(\d)\s+%", r"\1%", text.strip()).split():
        word = token.strip(",").lower()
        if match := _CHARACTERISTIC.match(token.strip(",")):
            characteristic = match.group(1) if "-" in match.group(1) else match.group(1).lower()
            put(characteristic, _checked(characteristic, match.group(2), temperatures))
        elif kind == COVER and word in ("open", "closed", "close"):
            put("target_position", "100" if word == "open" else "0")
        elif kind == COVER and word.endswith("%"):
            put("target_position", _checked("target_position", word, temperatures))
        elif word in ("on", "off") and kind != COVER:
            put("power", "true" if word == "on" else "false")
        elif word.endswith("%"):
            put("power", "true")
            put("brightness", _checked("brightness", word, temperatures))
        else:
            raise Unresolved(f"Not a setting: '{token}' in '{text}' — use on, off, 40% or characteristic=value")
    if not out:
        raise Unresolved("A line needs a setting after the colon: on, off, 40% or characteristic=value")
    return out


def split_lines(text: str) -> list[tuple[str, str]]:
    """(accessory, what follows its colon) per `;` or line of a list."""
    pairs = []
    for line in re.split(r"[;\n]", text):
        line = line.strip().lstrip("•→").strip()
        if not line:
            continue
        name, colon, rest = line.rpartition(":")
        if not colon or not name.strip() or not rest.strip():
            raise Unresolved(f"Expected 'accessory: setting', not '{line}'")
        pairs.append((name.strip(), rest.strip()))
    if not pairs:
        raise Unresolved("The list is empty")
    return pairs


def parse_actions(text: str, devices: Devices, temperatures: tuple[float, float]) -> list[dict]:
    """The rows of an automation's own actions, one per accessory and characteristic."""
    rows, seen = [], set()
    for name, setting in split_lines(text):
        place = devices.resolve(name)
        if place.key in seen:
            raise Unresolved(f"{place.target.label} is listed twice")
        seen.add(place.key)
        rows += rows_of(place, parse_setting(setting, place.target.kind, temperatures))
    return rows


def rows_of(place: Place, setting: dict[str, str]) -> list[dict]:
    return [{"accessory_id": place.target.id, "accessory": place.target.name, "room": place.target.room,
             "characteristic": characteristic, "value": value, **({"service_id": place.service_id} if place.service_id else {})}
            for characteristic, value in setting.items()]


def parse_conditions(text: str, devices: Devices) -> list[dict]:
    """The rows of `accessory: characteristic==value; …`; [] for `none`."""
    if text.strip().lower() == CLEAR:
        return []
    rows = []
    for name, rest in split_lines(text):
        match = _COMPARISON.match(rest)
        if not match:
            raise Unresolved(f"Not a condition: '{rest}' — use characteristic==value (also != < <= > >=)")
        place = devices.resolve(name)
        value = match.group(3)
        rows.append({"accessory_id": place.target.id, "accessory": place.target.name, "property": match.group(1).lower(),
                     "operator": "==" if match.group(2) == "=" else match.group(2),
                     "value": "true" if value.lower() in _TRUE else "false" if value.lower() in _FALSE else value,
                     **({"service_id": place.service_id} if place.service_id else {})})
    return rows


# --- comparing and writing out --------------------------------------------------------------------

def plain_value(value) -> str:
    """One spelling per value: HomeKit reads a written `true` back as `1`, a 30 as `30.0`."""
    text = str(value).strip().lower()
    if text in ("true", "false"):
        return "1" if text == "true" else "0"
    number = _number(text)
    return f"{number:g}" if number is not None else text


def rows_match(wanted: list[dict], found: list[dict]) -> bool:
    """Whether the actions read back are the ones asked for, in any order. HomeClaw names the
    service of a row only where the accessory has several, so a wanted one may go unreported."""
    left = list(found)
    for row in wanted:
        hit = next((f for f in left if str(f.get("accessory_id") or "").upper() == row["accessory_id"]
                    and f.get("characteristic") == row["characteristic"]
                    and plain_value(f.get("value")) == plain_value(row["value"])
                    and str(f.get("service_id") or "").upper() in ("", str(row.get("service_id") or "").upper())), None)
        if hit is None:
            return False
        left.remove(hit)
    return not left


def setting_text(setting: dict[str, str]) -> str:
    """A setting in the notation `parse_setting` reads, nothing left out."""
    rest = {k: str(v).strip() for k, v in setting.items()}
    parts = []
    if "power" in rest:
        on = plain_value(rest.pop("power")) == "1"
        parts.append("on" if on else "off")
        if on and "brightness" in rest:
            parts.append(f"{plain_value(rest.pop('brightness'))}%")
    return " ".join(parts + [f"{k}={plain_value(v)}" for k, v in rest.items()])


def grouped(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """The rows per accessory and service, in the order they came."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        key = str(row.get("accessory_id") or "").upper(), str(row.get("service_id") or "").upper()
        groups.setdefault(key, []).append(row)
    return groups


def setting_of(rows: list[dict]) -> dict[str, str]:
    return {str(r.get("characteristic")): str(r.get("value")) for r in rows}


def action_lines(rows: list[dict], devices: Devices) -> list[str]:
    """A line per accessory, `Name [Room] (REF): on 30%`."""
    return [f"{devices.label(group[0])}: {setting_text(setting_of(group))}" for group in grouped(rows).values()]


def merged(current: dict[str, str], change: dict[str, str]) -> dict[str, str]:
    """A setting after a change to it. What the change does not name stays, except what would
    contradict it: a lamp turned off keeps no brightness or colour, and a colour and a colour
    temperature replace each other."""
    out = dict(current)
    if change.get("power") == "false":
        out = {k: v for k, v in out.items() if k != "brightness" and k not in COLOUR}
    if "color_temperature" in change:
        out = {k: v for k, v in out.items() if k not in ("hue", "saturation")}
    elif change.keys() & COLOUR:
        out.pop("color_temperature", None)
    return {**out, **change}


def weekdays_text(days: Iterable[int]) -> str:
    days = tuple(days)
    if days in ((), tuple(range(1, 8))):
        return "daily"
    return {(2, 3, 4, 5, 6): "mon-fri", (1, 7): "sat,sun"}.get(days) or ",".join(DAY_NAMES[d - 1].lower() for d in days)


def revert_text(seconds: Optional[int]) -> str:
    if not seconds:
        return CLEAR
    for size, unit in ((3600, "h"), (60, "m")):
        if seconds % size == 0:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"
