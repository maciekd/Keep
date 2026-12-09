---
name: linear
summary: "the user's Linear issues: what is on their plate, search and read an issue, file one, change its state, assignee or priority, comment"
commands: [linear_issues, search_linear, read_linear_issue, create_linear_issue, update_linear_issue, comment_linear_issue]
sections: [linear]
---
The LINEAR data sent with this reference names the account, the teams with each team's states, and the open projects.

`linear_issues(assignee: str = "me", team: str = "", state: str = "", project: str = "")` — the open issues, most
urgent first. `assignee` is me, anyone, nobody or a person's name; `team` a team's key or name; `state` a state's
name, or a state type — triage, backlog, unstarted, started, completed, canceled — which is also how closed issues
are listed; `project` a project's name.

`search_linear(words: str)` — the issues matching the words, open or closed, in titles, descriptions and comments.

`read_linear_issue(id: str)` — one issue whole: description, sub-issues, the latest comments. `id` is the identifier
(ENG-123) or the issue's link.

`create_linear_issue(title: str, description: str = "", team: str = "", priority: str = "", assignee: str = "", due: YYYY-MM-DD = "", project: str = "")`
— files an issue; the description is Markdown. `priority` is urgent, high, medium, low or none. Nobody is assigned
unless `assignee` names someone (me included). With a `project` and no `team`, the issue goes to the project's team.

`update_linear_issue(id: str, state: str = "", assignee: str = "", priority: str = "", title: str = "", due: YYYY-MM-DD = "", project: str = "")`
— changes what is given and leaves the rest. The assignee nobody unassigns; none clears the due date or takes the
issue out of its project. A project takes only issues of its own teams.

`comment_linear_issue(id: str, text: str)` — adds a comment, Markdown.

In a new issue's description or a comment, `![alt](file#7)` puts that picture there and `[name](file#7)` links any
other file.

The three that write run at once, in the user's name.

### Stop-and-wait
Every command of this toolkit returns data: emit it and stop generating; the result arrives in the next round.
