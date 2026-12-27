---
name: homeclaw
summary: "HomeKit through HomeClaw: covers, the garage door, irrigation, the thermostat, other lights, scenes, automations, what changed"
commands: [homekit_cover, homekit_garage, homekit_valve, homekit_thermostat, homekit_light, homekit_scene, homekit_events, homekit_automations, homekit_automation_create, homekit_automation_edit, homekit_automation_enable, homekit_scene_edit]
---
The HOMEKIT (HOMECLAW) section of your prompt lists, room by room, the HomeKit accessories Keep's Hue and Plejd
integrations do not already bring, each line ending with its ref in brackets, e.g. `[A1B2C3D4]`. Several accessories
share a name, so pass the ref; a name works only when it is unique ("Name [Room]" narrows it to a room). A name that
fits several is refused with the candidates and their refs — pick one, never guess.

`homekit_cover(ref: str, position: open|close|0-100, dry_run: str = "")` — a cover (awning, zip screen, blind): `open`, `close` or a position 0–100 (% open)
`homekit_garage(ref: str, action: open|close, dry_run: str = "")` — the garage door; the ref may be left out when there is only one: `homekit_garage("open")`
`homekit_valve(ref: str, state: on|off, dry_run: str = "")` — an irrigation valve or zone: on waters until turned off or the controller's own timer ends
`homekit_thermostat(ref: str, celsius: float, dry_run: str = "")` — the thermostat's target temperature; the ref may be left out when there is one
`homekit_light(ref: str, state: on|off, dry_run: str = "")` — one of the lights listed there (Hue and Plejd lights are in the home toolkit)
`homekit_scene(name: str)` — run a HomeKit scene, by the name listed under "Scenes"
`homekit_events(since: str = "1h")` — what changed in these accessories, oldest first; since is `30m`, `6h`, `2d` or an ISO time
(default `1h`). Sensor readings and light tweaks are not in it — the section has the current values.
`homekit_automations(name: str = "")` — the HomeKit automations: when each fires, its conditions, whether it is disabled and
what it does. Without a name it lists them all, shortened; with one (part of a name) every setting is exact, brightness,
colour and hidden actions included, in the notation the commands below take. It says what HomeClaw cannot report.
`homekit_automation_create(name: str, trigger: str, actions: str, weekdays: str = "", conditions: str = "", window: str = "", revert: str = "")` — a new automation, on at once
`homekit_automation_edit(name: str, new_name: str = "", time: str = "", weekdays: str = "", conditions: str = "", window: str = "", revert: str = "")` — changes only what is given; `none` clears conditions, window or revert
`homekit_automation_enable(name: str, state: on|off)` — turns an automation on or off
`homekit_scene_edit(scene: str, changes: str)` — what a scene that an automation runs sets, by the scene's or the automation's name; accessories not named stay as they are
- trigger: `06:30`, `sunset-30` (minutes), `arrives`, `leaves`, `first_arrives`, `last_leaves` (`arrives me` for the owner alone),
  `button NAME #2: single` (or double, long; #2 is the button on a remote with several), `sensor NAME: contact_state=1`
- actions: `NAME: on 40%; NAME: off; NAME: on color_temperature=300`, or `scene NAME` to run an existing scene. Any setting is
  `characteristic=value`. In changes, `NAME: remove` takes the accessory out.
- NAME is `Lamp [Room]` or a ref; every accessory works here, Hue and Plejd lamps too
- weekdays: `mon-fri`, `sat,sun`, `daily`; window: `after sunset-30, before 23:00`; revert: `10m`
- conditions: `NAME: power==0; NAME: current_light_level<30`; an edit replaces them all

Limits: the hidden actions of an automation made in the Home app cannot be edited, only copied into a new automation. One created
here gets a visible scene of its name and stays editable; renaming it leaves that scene's name. An edit cannot change a button,
sensor or presence trigger. Deleting, and "selected people" or threshold triggers, are for the Home app. These four ask the user for
approval, after a dry run; "Not confirmed" means the read-back did not show the change.
Keep itself verifies the runs of the timed automations: the accessories a run sets are read 3 minutes before it fires
and again a few minutes after, and only a deviation reaches you — a system turn naming the accessory, what the run set,
what it reports, the state before the run and HomeClaw's log of it. A run where everything took is a log line and
nothing more, so there is nothing for a watch item to check.

The accessory commands send the change and wait for the accessory to confirm it; the reply says when it
reports something else. Where a command has it, pass `dry_run` as `dry_run` — `homekit_cover("A1B2C3D4", 40, "dry_run")` — to
have HomeClaw check the request without acting; do that when unsure whether a value is accepted. Opening the garage
door and thermostat commands ask the user for approval first. A thermostat target outside the configured range is
refused and the reply names the range. When a command answers that HomeClaw is not running, tell the user the
HomeClaw app on the server's Mac must be started; do not retry.
