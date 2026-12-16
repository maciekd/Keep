"""One-off rewrites of config.yaml itself, run by ConfigManager before the sections are read.

2026-10-07: the mail and calendar integrations hold accounts. The `email` (Gmail), `icloud_email`
and `calendar` (iCloud CalDAV) sections became entries of `imap.accounts` and `caldav.accounts`,
and `Gmail` / `iCloud Email` in `enabled_integrations` became `IMAP Mail`. An old section is
moved, then left in place commented out (`# migrated <date>`), so the file explains itself and a
second run finds nothing to do. ruamel keeps every other comment. What moved is logged line by
line and summarised in `pending_note`, which the launcher posts as a system note once the dialog
history is up (this module is `common`, below the assistant).

2026-11-30: voice became two things with a switch each. The spoken side of a request (TTS, voice
id — what the phone app's voice runs on) is on every server; `interfaces.voice.enabled` is now
the server's own microphones and speakers alone, which `local_outposts.enabled` used to switch
inside it, and `voice_discovery.enabled` is `voice_id.discovery`. The old keys are taken out and
what they said is kept: voice on with the outposts off becomes voice off. Nothing changes for the
household, so this one leaves no note.

2026-12-16: `approve_guarded_commands` is `ask_before_browser_actions`, its value kept: the old name
read as the switch of every approval, and it is the browser's alone. No note either."""
import io
import re
import time
from pathlib import Path
from typing import Any, Optional

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq

from common import ConfigBackups, PrivateFile
from common.logging import info, trace, error

ENABLED_KEY = "enabled_integrations"
IMAP_INTEGRATION = "IMAP Mail"
OLD_MAIL_INTEGRATIONS = ("gmail", "icloudemail")
# old section -> the name and preset of the imap account it becomes
MAIL_SECTIONS = {"email": ("Gmail", "gmail"), "icloud_email": ("iCloud", "icloud")}
CALENDAR_SECTION = "calendar"
OUTPOSTS_SECTION = "local_outposts"
DISCOVERY_SECTION = "voice_discovery"
VOICE_ID_SECTION = "voice_id"
OLD_BROWSER_APPROVAL_KEY = "approve_guarded_commands"
BROWSER_APPROVAL_KEY = "ask_before_browser_actions"

# The note for the household, set by the last run that changed something and taken once.
pending_note: Optional[str] = None


def _integration_key(name: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]", "", re.sub(r"&|\band\b", "", str(name).lower()))


def _voice_needed(data: dict) -> bool:
    outposts = data.get(OUTPOSTS_SECTION)
    return (isinstance(outposts, dict) and "enabled" in outposts) or DISCOVERY_SECTION in data


def needed(data: dict) -> bool:
    """Whether a loaded config.yaml (plain dicts) still has something to migrate."""
    if not isinstance(data, dict):
        return False
    if _voice_needed(data) or OLD_BROWSER_APPROVAL_KEY in data:
        return True
    if any(isinstance(data.get(section), dict) for section in (*MAIL_SECTIONS, CALENDAR_SECTION)):
        return True
    listed = data.get(ENABLED_KEY) or []
    listed = [listed] if isinstance(listed, str) else listed
    return isinstance(listed, list) and any(_integration_key(n) in OLD_MAIL_INTEGRATIONS for n in listed)


def _yaml() -> YAML:
    y = YAML(typ="rt")
    y.preserve_quotes = True
    y.width = 4096
    y.indent(mapping=2, sequence=4, offset=2)
    return y


def _commented_out(yaml: YAML, section: str, node, date_text: str) -> str:
    """The old section as YAML text, every line a comment, headed by the migration date."""
    buffer = io.StringIO()
    yaml.dump(CommentedMap({section: node}), buffer)
    # ruamel prefixes each line with "# " itself when the text is set as a comment.
    lines = [f"migrated {date_text}: `{section}` became an account entry below, kept for reference"]
    lines += buffer.getvalue().rstrip("\n").splitlines()
    return "\n".join(lines)


def _accounts_list(data: CommentedMap, section: str, position: int) -> CommentedSeq:
    parent = data.get(section)
    if not isinstance(parent, dict):
        parent = CommentedMap()
        data.insert(position, section, parent)
    accounts = parent.get("accounts")
    if not isinstance(accounts, list):
        accounts = parent["accounts"] = CommentedSeq()
    return accounts


# Lives here, not in ConfigStore: the migration runs while ConfigManager's module-level instance
# loads, which can be in the middle of ConfigStore's own import (the launcher imports Migrations →
# ConfigStore → ConfigManager), so nothing above ConfigManager may be imported from here.
_PLACEHOLDER_RE = re.compile(r"YOUR_|CHANGE_ME|_HERE\b|DEVICE_UUID", re.IGNORECASE)


def looks_like_placeholder(value: Any) -> bool:
    """A value still holding the example's placeholder (YOUR_APP_PASSWORD, CHANGE_ME, DEVICE_UUID…),
    looked for inside lists and mappings too."""
    if isinstance(value, str):
        return bool(_PLACEHOLDER_RE.search(value))
    if isinstance(value, dict):
        return any(looks_like_placeholder(v) for v in value.values())
    if isinstance(value, list):
        return any(looks_like_placeholder(v) for v in value)
    return False


def _account(fields: list[tuple[str, object]]) -> CommentedMap:
    """The entry out of an old section's fields: an empty value or a copied example placeholder
    (YOUR_APP_PASSWORD) is left out, so a never-filled section carries nothing over."""
    account = CommentedMap()
    for key, value in fields:
        if value not in (None, "", []) and not looks_like_placeholder(value):
            account[key] = value
    return account


def migrate_voice(data: CommentedMap) -> list[str]:
    """The voice keys of 2026-11-30, in place; returns one line per change."""
    done: list[str] = []
    outposts = data.get(OUTPOSTS_SECTION)
    if isinstance(outposts, dict) and "enabled" in outposts:
        mics_on = bool(outposts.pop("enabled"))
        done.append(f"{OUTPOSTS_SECTION}.enabled removed (interfaces.voice.enabled is the switch of the "
                    f"server's own microphones and speakers)")
        interfaces = data.get("interfaces")
        voice = interfaces.get("voice") if isinstance(interfaces, dict) else None
        if not mics_on and isinstance(voice, dict) and voice.get("enabled"):
            voice["enabled"] = False
            done.append("interfaces.voice.enabled: false (the server's microphones were off; "
                        "the phone app's voice needs no switch)")
    if DISCOVERY_SECTION in data:
        position = list(data.keys()).index(DISCOVERY_SECTION)
        old = data.pop(DISCOVERY_SECTION)
        data.ca.items.pop(DISCOVERY_SECTION, None)
        done.append(f"{DISCOVERY_SECTION} removed ({VOICE_ID_SECTION}.discovery is its switch)")
        if isinstance(old, dict) and old.get("enabled") is False:
            voice_id = data.get(VOICE_ID_SECTION)
            if not isinstance(voice_id, dict):
                voice_id = CommentedMap()
                data.insert(position, VOICE_ID_SECTION, voice_id)
            voice_id.setdefault("discovery", False)
            done.append(f"{VOICE_ID_SECTION}.discovery: false (the discovery was off)")
    return done


def migrate_browser_approval(data: CommentedMap) -> list[str]:
    """The key renamed on 2026-12-16, in place; returns one line per change."""
    if OLD_BROWSER_APPROVAL_KEY not in data:
        return []
    position = list(data.keys()).index(OLD_BROWSER_APPROVAL_KEY)
    # The comment over the next section hangs on this key: it moves along.
    comment = data.ca.items.pop(OLD_BROWSER_APPROVAL_KEY, None)
    value = data.pop(OLD_BROWSER_APPROVAL_KEY)
    if BROWSER_APPROVAL_KEY in data:
        return [f"{OLD_BROWSER_APPROVAL_KEY} removed ({BROWSER_APPROVAL_KEY} is set)"]
    data.insert(position, BROWSER_APPROVAL_KEY, value)
    if comment is not None:
        data.ca.items[BROWSER_APPROVAL_KEY] = comment
    return [f"{OLD_BROWSER_APPROVAL_KEY} → {BROWSER_APPROVAL_KEY} ({value})"]


def migrate(data: CommentedMap, date_text: str) -> list[str]:
    """Apply the mail and calendar mappings to the round-trip tree in place; returns one line
    per change."""
    done: list[str] = []
    yaml = _yaml()
    comments: dict[str, list[str]] = {}
    migrated_icloud_mail = False
    for section, (name, preset) in MAIL_SECTIONS.items():
        old = data.get(section)
        if not isinstance(old, dict):
            continue
        position = list(data.keys()).index(section)
        comments.setdefault("imap", []).append(_commented_out(yaml, section, old, date_text))
        del data[section]
        data.ca.items.pop(section, None)
        accounts = _accounts_list(data, "imap", position)
        account = _account([("name", name), ("preset", preset), ("address", old.get("address")),
                            ("password", old.get("password")), ("smtp_host", old.get("smtp_host")),
                            ("smtp_port", old.get("smtp_port"))])
        if "address" not in account:
            done.append(f"{section} held no address (empty or the example's placeholders) — no account made of it")
            continue
        accounts.append(account)
        done.append(f"{section} → imap.accounts[{len(accounts) - 1}] (name {name}, preset {preset})")
        migrated_icloud_mail |= preset == "icloud"
    old = data.get(CALENDAR_SECTION)
    if isinstance(old, dict):
        position = list(data.keys()).index(CALENDAR_SECTION)
        comments.setdefault("caldav", []).append(_commented_out(yaml, CALENDAR_SECTION, old, date_text))
        del data[CALENDAR_SECTION]
        data.ca.items.pop(CALENDAR_SECTION, None)
        accounts = _accounts_list(data, "caldav", position)
        account = _account([("name", "iCloud"), ("preset", "icloud"), ("username", old.get("username")),
                            ("password", old.get("password")),
                            ("default_calendar", old.get("default_calendar") or "Home"),
                            ("shown_calendars", old.get("shown_calendars", []))])
        if "username" not in account:
            done.append(f"{CALENDAR_SECTION} held no username (empty or the example's placeholders) — no account made of it")
        else:
            accounts.append(account)
            done.append(f"{CALENDAR_SECTION} → caldav.accounts[{len(accounts) - 1}] (name iCloud, preset icloud)")
    for section, texts in comments.items():
        data.yaml_set_comment_before_after_key(section, before="\n".join(texts))

    listed = data.get(ENABLED_KEY)
    if isinstance(listed, str):
        listed = data[ENABLED_KEY] = CommentedSeq([listed])
    if isinstance(listed, list):
        # The first old name takes IMAP Mail's place in the list, the others go.
        has_imap = any(_integration_key(n) == _integration_key(IMAP_INTEGRATION) for n in listed)
        surplus = []
        for i, old_name in enumerate(listed):
            if _integration_key(old_name) not in OLD_MAIL_INTEGRATIONS:
                continue
            if has_imap:
                surplus.append(i)
                done.append(f"{ENABLED_KEY}: {old_name} removed ({IMAP_INTEGRATION} is listed)")
            else:
                listed[i] = IMAP_INTEGRATION
                has_imap = True
                done.append(f"{ENABLED_KEY}: {old_name} → {IMAP_INTEGRATION}")
        for i in reversed(surplus):
            del listed[i]
    if migrated_icloud_mail:
        mail = data.get("mail")
        if not isinstance(mail, dict):
            mail = CommentedMap()
            data.insert(list(data.keys()).index("imap") + 1, "mail", mail)
        if not mail.get("send_from"):
            mail["send_from"] = "iCloud"
            done.append("mail.send_from: iCloud (send_email sent from iCloud before)")
    return done


def run(path: str) -> list[str]:
    """Migrate config.yaml at *path* when it still has the old sections; the file is rewritten
    only when something moved. Returns the change lines (empty when there was nothing to do)."""
    global pending_note
    file = Path(path)
    yaml = _yaml()
    try:
        data = yaml.load(file.read_text())
    except Exception as e:
        error(f"Config migration: {file.name} could not be read round-trip ({type(e).__name__}: {e}) — not migrated")
        return []
    if not isinstance(data, CommentedMap) or not needed(data):
        trace("Config migration: nothing to migrate")
        return []
    date_text = time.strftime("%Y-%m-%d")
    moved = migrate(data, date_text)
    done = moved + migrate_voice(data) + migrate_browser_approval(data)
    if not done:
        trace("Config migration: the old sections held nothing to move")
        return []
    ConfigBackups.take(file, ConfigBackups.MIGRATION_LABEL)
    dumped = io.StringIO()
    yaml.dump(data, dumped)
    PrivateFile.write(file, dumped.getvalue())
    for line in done:
        info(f"Config migration: {line}")
    if moved:
        pending_note = ("Config: the mail and calendar settings were moved to the new accounts layout — "
                        + "; ".join(moved) + ". The old sections stay in config.yaml commented out.")
    else:
        trace("Config migration: nothing the household needs telling")
    return done


def take_note() -> Optional[str]:
    """The summary of the last run that changed something, once; None otherwise."""
    global pending_note
    note, pending_note = pending_note, None
    return note
