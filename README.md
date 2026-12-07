# research-dashboard

Repo-agnostic ledger of research questions → commit links + experiments + assets, with stable
takeaways as a searchable knowledge base, wandb metric polling, and a local review GUI.

- **View**: `python3 ledger_serve.py` → http://127.0.0.1:8777 (question nav left, detail right,
  cropped live feed when nothing is selected).
- **Idea canvas**: http://127.0.0.1:8777/ideas — drag and resize idea cards, drag a connector
  between cards to draw an arrow, expand cards for notes and linked experiments, and autosave to `data/ideas.json`.
- **Experiment index**: http://127.0.0.1:8777/experiments — search, filter, and group saved
  experiments plus jobs observed by the live dashboard. Assign an experiment to an idea from
  the list; those links are saved in `data/experiment_links.json`. The jobs poller retains
  observed jobs in `data/job_history.json` after they leave the live queue.
- **Live clusters / GPUs**: http://127.0.0.1:8777/jobs — current jobs and cluster capacity.
  The page also shows, on every tab, the OpenRelay GPUs the infra org can use right now
  (`openrelay_free.py`, via the logged-in `orl` CLI, cached 2 min): free units on fixed-cost nodes
  (owned SJC15 RTX PRO 6000, leased MI355X, …) first, then infra-held nodes on other owners'
  hardware, pay-per-use capacity, and free-but-unusable units (customer contracts, draining).
  Edit `HOST_COST` / `NODE_COST` / `CUSTOMER_ORGS` there when the cost model changes.
- **Write** (agents): the `ledger_mcp.py` stdio MCP server (register in a repo's `.mcp.json`) —
  `ledger_guide`, `ledger_search`, `ledger_add_question`, `ledger_add_diff`, `ledger_add_experiment`,
  `ledger_add_asset`, `ledger_update`, `ledger_list`, `ledger_show`. CLI equivalent: `ledger.py -h`.
- **Metrics**: `fetch_metrics.py --sweep` pulls linked wandb metrics (stdlib GraphQL, `~/.netrc`
  auth) into `data/metrics/`; run it from cron every 5 minutes.
- **Data**: `data/{questions,diffs,experiments,patches,metrics}` — one JSON per entry, gitignored
  (`UWLAB_LEDGER_ROOT` overrides the location).

Used from [UWLab-patrick-private](https://github.com/yandaboa/UWLab-patrick-private) — see its
`CLAUDE.md` for the agent conventions (search first, commit before registering, telegraphic entries).
