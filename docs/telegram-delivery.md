# Durable Telegram delivery

Enabled experiment notifications first commit to a private host-local outbox.
Acceptance means surviving local storage contains the event; it does not mean
Telegram delivered it. Experiments do not wait for network calls or retry delays.
Keep the delivery service running independently of experiments so it can recover
from a killed detached worker, logout, restart, and a final deferred message.

## Choose one authority

Single-host mode uses a local sender. Every process and worktree for the same
account, bot and destination shares its configured state directory. Bot-wide
request ownership and cooldown span destinations on that host. Other user
accounts and independent hosts must use the relay; local locks cannot coordinate
independent filesystems. Do not use these local files on NFS.

For multiple hosts, choose one reachable relay. Every participating experiment,
including experiments on the coordinator host, uses producer mode pointing to
that relay. The relay accepts authenticated HTTPS submissions, commits them to
SQLite with EXTRA synchronous transactions, and bridges them idempotently into its
local sender outbox. The relay sends no acceptance receipt before that commit.
EXTRA also synchronizes the rollback-journal directory at commit, protecting
the last acknowledged transaction across power loss on supported storage. See
[SQLite synchronous durability](https://www.sqlite.org/pragma.html#pragma_synchronous).
The producer checks the exact event ID and content digest and retains its payload
and receipt. Repeating the same ID and payload does not create another event;
reusing an ID with different content is rejected and retained as blocked.

Run one relay authority for a bot. A second relay on independent storage is not a
safe failover. Stop and verify the original authority before restoring its state
on another machine. A timed-out lease does not authorize a concurrent sender.
Kernel-held local request ownership lasts until release or process death. If an
API response is lost around process death, Telegram might already have accepted
the request: retries can produce duplicates. This is durable at-least-once
attempts with an explicitly recorded ambiguous boundary, not exactly-once delivery.
Confirmed parts are retained and are not normally resent.

Producer state is additionally namespaced by relay URL and producer identity,
so it cannot be mistaken for authority work on the same machine. Separate
explicit state roots remain recommended for operational clarity. Never run old
direct senders alongside this deployment. Producer mode
never falls back to direct Telegram delivery when the relay is unavailable. Any
relay routing variable, even an incomplete configuration or empty URL, selects
an isolated producer outbox. Missing routing settings block handoff visibly; they
do not select a direct sender. Omit all relay routing variables for local mode.
Independent bots have separate request ownership. Eligible streams rotate within
a sender queue; a rejected event does not delete its content or block unrelated
healthy streams. Ordering is acceptance order within a stream, not total order
by unsynchronized host clocks. Deferred heads preserve their stream dependency.

## Configuration

Existing `telegram.enabled`, `verify_env`, `progress_pct`, `TELEGRAM_API_KEY`, and
`CHAT_ID` retain their meanings. Environment values take precedence over dotenv
values. Experiment code still resolves its existing explicit provider; management
commands read environment variables unless `--env-file` is explicitly supplied.
`--env-file` precedes the management subcommand. It never overrides an existing
environment variable. Missing credentials are an error, not delivery success.

The new delivery settings are environment variables so existing dataset
configuration and scientific checkpoint identities remain independent of routing:

| Variable | Purpose |
| --- | --- |
| `XDG_STATE_HOME` | Absolute durable local state root; default `~/.local/state` |
| `DDOS_TELEGRAM_RELAY_URL` | Verified HTTPS origin; set only for producers |
| `DDOS_TELEGRAM_RELAY_PRODUCER` | Producer identity authorized by the relay |
| `DDOS_TELEGRAM_RELAY_SECRET_FILE` | Private bearer-secret file for that identity |
| `DDOS_TELEGRAM_RELAY_CA_FILE` | Trusted relay CA/certificate; omitted means system trust |
| `DDOS_TELEGRAM_RELAY_BOT` | Authorized bot alias, such as `research` |
| `DDOS_TELEGRAM_BOT_INTERVAL_SECONDS` | Minimum interval between bot requests; at least `0.04` seconds |
| `DDOS_TELEGRAM_CHAT_INTERVAL_SECONDS` | Minimum destination interval; at least `1.05` seconds for private chats and `3.1` for negative group chat IDs |
| `DDOS_TELEGRAM_MIGRATE_LEGACY` | Explicit legacy cutover opt-in; use `1` only after stopping old producers |

Use an absolute state root on surviving local storage with adequate free space.
Files and directories are private to the account. Do not share an authority's
SQLite database across hosts. Back up surviving queue, receipt, quarantine,
authority-control, and relay files consistently; loss of the only durable disk
cannot be repaired by a delivery protocol. Pending events are not automatically
expired or purged. Confirmed receipts currently remain indefinitely; plan disk
capacity and inspect it periodically.

## Non-root Linux setup

These are user-side setup commands, not commands run automatically by experiments.
They use placeholders; choose an already approved private network address and
unprivileged reachable port. No remote access or production service changes are
performed by tests. The relay must be reachable from both hosts over that network.
Firewall/routing changes may need an administrator; a producer keeps its pending
records if this prerequisite is unavailable. Do not expose the relay publicly
merely to avoid arranging private connectivity.

Assume the checked-out repository and pinned environment are already available
at `~/src/DDoS-Detector`. Install dependencies using the repository's normal
procedure. On the coordinator, create separate private state and configuration:

```sh
umask 077
install -d -m 700 "$HOME/.config/ddos-telegram" "$HOME/.local/state/ddos-telegram-authority"
cd "$HOME/.config/ddos-telegram"
openssl rand -hex 32 > host-a.secret
openssl rand -hex 32 > host-b.secret
openssl req -x509 -newkey rsa:3072 -nodes -days 365 \
  -keyout relay.key -out relay.crt -subj '/CN=relay.example.net' \
  -addext 'subjectAltName=DNS:relay.example.net'
chmod 600 relay.key host-a.secret host-b.secret
openssl x509 -in relay.crt -noout -fingerprint -sha256
```

Use a certificate issued by an existing trusted CA when available. For the shown
private certificate, verify its fingerprint through an independently trusted
channel before installing `relay.crt` on producers. Transfer each producer's
individual secret through an approved secure channel; never commit it, paste it
into tickets, send it in a URL, or give one producer another producer's secret.
Certificate expiry and hostname verification remain enforced. No insecure-TLS
switch exists. HTTP redirects are rejected to protect bearer credentials.

Create `~/.config/ddos-telegram/relay.json` with real authorized destination IDs:

```json
{
  "bots": {
    "research": {
      "token_env": "TELEGRAM_API_KEY",
      "default_chat_id": "DESTINATION_ID"
    }
  },
  "producers": {
    "host-a": {
      "secret_env": "DDOS_RELAY_A_SECRET",
      "destinations": {"research": ["DESTINATION_ID"]}
    },
    "host-b": {
      "secret_env": "DDOS_RELAY_B_SECRET",
      "destinations": {"research": ["DESTINATION_ID"]}
    }
  }
}
```

Create a private `authority.env` on the coordinator. Supply the actual token and
secrets locally; the following shows the required keys without actual values:

```dotenv
TELEGRAM_API_KEY=PRIVATE_BOT_TOKEN
CHAT_ID=DESTINATION_ID
DDOS_RELAY_A_SECRET=PRIVATE_HOST_A_SECRET
DDOS_RELAY_B_SECRET=PRIVATE_HOST_B_SECRET
XDG_STATE_HOME=/home/USER/.local/state/ddos-telegram-authority
PTB_TIMEDELTA=true
DDOS_TELEGRAM_RELAY_LISTEN_HOST=APPROVED_PRIVATE_INTERFACE
DDOS_TELEGRAM_RELAY_LISTEN_PORT=APPROVED_USER_PORT
```

Do not put producer routing variables in `authority.env`. Set file modes:

```sh
chmod 600 "$HOME/.config/ddos-telegram/relay.json" "$HOME/.config/ddos-telegram/authority.env"
```

On each producer, create private `producer.env`, `producer.secret`, and `relay.crt`
under `~/.config/ddos-telegram`. Substitute that host's identity and secret:

```dotenv
TELEGRAM_API_KEY=PRIVATE_BOT_TOKEN
CHAT_ID=DESTINATION_ID
XDG_STATE_HOME=/home/USER/.local/state/ddos-telegram-producer
DDOS_TELEGRAM_RELAY_URL=https://relay.example.net:APPROVED_USER_PORT
DDOS_TELEGRAM_RELAY_PRODUCER=host-a
DDOS_TELEGRAM_RELAY_SECRET_FILE=/home/USER/.config/ddos-telegram/producer.secret
DDOS_TELEGRAM_RELAY_CA_FILE=/home/USER/.config/ddos-telegram/relay.crt
DDOS_TELEGRAM_RELAY_BOT=research
PTB_TIMEDELTA=true
```

Host B uses `DDOS_TELEGRAM_RELAY_PRODUCER=host-b`. Both hosts use the same alias
and authorized destination. The experiment Make targets automatically load the selected producer environment before
launching the original script, so routing does not depend on the calling shell.
Direct `python script.py` invocations bypass Make; export this environment or use
the explicit dotenv provider for those launches. Producer records contain no bot token,
and the protocol transmits only the bot alias; the existing producer API still
resolves its bot credential to preserve configuration compatibility.

### Automatic user service setup

After placing the private role files above on each host, run the ordinary setup:

```sh
cd "$HOME/src/DDoS-Detector"
make dependencies
```

Dependency installation finishes before Make calls `services-setup`. On Linux,
this installs and enables the existing boot-recovery backend for effective OOM/
boot policies. It never starts or replays registered experiments, changes retry
budgets, or clears a deliberate maintenance pause. OOM supervision remains part
of each experiment; no second OOM supervisor service is created.

Telegram setup discovers `authority.env`, `producer.env`, and `local.env` under
`${XDG_CONFIG_HOME:-$HOME/.config}/ddos-telegram`. The coordinator can have both
an authority and a producer file, with separate state roots. A local file cannot
be combined with relay roles. Without these files, the checkout's private `.env`
is used for single-host delivery, or producer delivery if any relay routing
variable is present. Incomplete producer configuration never selects a local
sender. Files must belong to the account, be regular files rather than symlinks,
and have mode 0600. Environment values are literal; use absolute paths.

Setup validates all selected roles before installing any Telegram units, then
writes host/account/checkout-scoped units and guarded launchers. It enables and
starts configured Telegram services, verifies active status, and leaves active
instances running without restarting them. The ordinary experiment Make targets also pass the selected producer/local environment
to the original script before its recovery enrollment. No `systemctl` commands are
required for normal installation. To repeat only service setup without reinstalling packages:

```sh
make services-setup
```

The printed JSON identifies the exact unit for status and journal inspection.
Service units and launchers contain private environment file paths, not tokens.
The launcher checks its machine/account/checkout identity before reading secrets
or launching delivery, including when home directories are shared between hosts.
Experiment recovery stores only the selected provider path and file fingerprints,
including referenced producer secrets and CA files. It restores notification
routing after reboot without putting credentials in recovery records or changing
scientific environment controls. Changed or unavailable providers block replay
for inspection; setup does not silently migrate an existing recovery state root.
Do not move the checkout or interpreter after setup. Configuration changes to an
already running service require a planned restart; setup does not interrupt it.

Setup attempts noninteractive user lingering without sudo and verifies it. Denied
permission, an unavailable user manager, invalid role files or conflicting manually
installed units produce a blocked result and a failing Make target. Boot recovery
can use its existing verified cron fallback; Telegram service supervision currently
requires systemd with lingering. An administrator may still need to grant that host
prerequisite. macOS and Windows report a clear skip and install no Linux services.
Missing Telegram credentials are reported as not configured, never as delivery
protection. Setup cannot choose a coordinator address, authenticate a TLS identity,
create real bot credentials, arrange routing or adopt old running experiments.

Use a planned cutover after old workloads can be stopped. Never run old direct
senders alongside the new relay. Existing manually installed `ddos-telegram-*.service`
units must be reviewed and migrated before automatic installation; setup refuses to
overwrite them or create a competing sender. Keep pending state during migration.
The existing recovery disable/uninstall controls remain persistent across setup.
For a Telegram pause, disable its policy before repeating dependency setup and stop
the exact printed unit; queued work remains on disk.

No-login startup of the existing guarded recovery launcher was verified in a
disposable Debian guest with genuine reset and lingering, without SSH or login.
That evidence does not certify another host's permissions or startup configuration.

## Inspection, retry and repair

From the repository root, with the selected role's environment configured:

```sh
venv/bin/python -m utils.telegram_delivery --env-file "$HOME/.config/ddos-telegram/producer.env" status
make telegram-queue-status
make telegram-queue-logs
make telegram-queue-legacy-audit
make telegram-queue-test
venv/bin/python -m utils.telegram_relay status ORIGINAL_ITEM_ID
venv/bin/python -m utils.telegram_delivery retry ORIGINAL_ITEM_ID --relay
```

The standalone `python telegram_bot.py` and `--help` display usage without
reading credentials or sending messages. Only `python telegram_bot.py --send-test`
explicitly queues a real test notification.

`status` and `logs` are read-only summaries, not Telegram tests. They include
counts, oldest pending age, per-origin/run counters, retry deadlines, errors,
part confirmations, authority cooldown and process ownership. A local
`relay_accepted` record is a retained handoff receipt; use relay status for actual
Telegram delivery, blocked state and per-part message IDs. `--relay` requires an
original item ID from the producer outbox, not an authority event ID. One producer
cannot inspect or retry another producer's records.

After correcting a local destination/formatting issue, target one retained event:

```sh
venv/bin/python -m utils.telegram_delivery retry ITEM_OR_EVENT_ID
```

Retry preserves known confirmed parts and provider cooldown. It refuses confirmed,
in-flight and handed-off events and active outbound request ownership. A relay
retry targets its retained bridge/sender record. If authority credentials were
repaired, run the explicit local authority command with `--credentials-repaired`;
this clears the credential block without resetting bot/chat cooldown. Token
rotation changes credential-derived queue identity; do not assume a new token
automatically discovers an old credential's outbox. Preserve the old state and
perform an explicit reviewed migration rather than deleting it.

Malformed local JSONL stops normal reading and preserves the original file.
To explicitly recover valid lines while retaining exact corrupt evidence:

```sh
venv/bin/python -m utils.telegram_delivery quarantine
```

The command acquires short maintenance ownership, archives the exact original
bytes privately with fsync, records every malformed line's original bytes and
line number in quarantine, and atomically restores valid records in their
original order. Duplicates are not silently removed. A write/storage failure does
not replace the original queue before the atomic replacement step. Inspect the
returned private archive/quarantine paths locally; never publish payloads or
credentials. Repair quarantined events only after reviewing their actual known
content and identity. There is no automatic inference of messages from logs.

## Inbound runtime control

Outbound dispatch and inbound `getUpdates` ownership are separate. The default
shared notification bot supports inbound runtime control on one designated host;
its existing local authenticated fan-out remains available to that host's runs.
A local polling lock does not coordinate different machines. Do not start inbound
pollers for the same token on multiple hosts. HPO remains outbound-only.

For runtime control on several hosts, provision a distinct control bot per host
and set that host's `DDOS_TELEGRAM_CONTROL_API_KEY` privately. Keep
`TELEGRAM_API_KEY` identical for the shared outbound notification bot. Existing
strict chat authorization, execution targeting, update IDs and skip parsing still
apply. Control bots do not bypass outbound rate coordination and are not extra
notification senders. This is an explicit nonconflicting topology, not
cross-host command fan-out from one shared poller. Verify each control bot is
authorized for the configured chat before planned experiment restart.

## Safe cutover, migration and rollback

Do not interrupt active experiments for this change. Plan the cutover when the
user can stop/restart workloads normally. Already-running Python processes keep
their old code and configuration; pulling a revision does not upgrade them.

1. Record the running revision and effective notification settings on each host.
2. Read surviving legacy queues with `legacy-audit`, without replaying logs.
3. Stop old producers and their old senders at a coordinated safe boundary.
4. Back up state privately. Configure one relay and all producer environments.
5. Use `DDOS_TELEGRAM_MIGRATE_LEGACY=1` only during that coordinated cutover,
   with the original credentials and destination. The migration archives original
   bytes and retains records; inspect corrupt evidence explicitly. Remove the
   opt-in afterward. Changing `XDG_STATE_HOME`, relay URL, producer identity, or local/producer role
   does not move existing durable outboxes automatically; retain the original directory and arrange an explicit
   verified state transfer before starting its replacement producer service.
6. Start the user services, inspect roles/health and pending counts, then launch
   new experiments with the same explicit routing configuration.
7. Verify local acceptance, relay acceptance and API confirmation separately.

Pause delivery with `systemctl --user stop UNIT`; disable with
`systemctl --user disable UNIT`. For uninstall, stop/disable the task-owned unit,
remove only that unit file, then run `systemctl --user daemon-reload`. Preserve all
outboxes, SQLite journals, cooldowns, receipts and quarantine. Never purge pending
work as an uninstall default. Detached workers already running may finish their
current work; verify worker ownership in status before considering an authority
stopped. Do not start an alternate authority while a prior sender is active.
A rollback must preserve these records and avoid restarting an old sender against
the same bot concurrently. Storage snapshots require stopped writers or a proper
consistent SQLite backup.

The current incident's supplied excerpts do not establish exact deployed
revisions, historical queue contents, API acknowledgements, or a precise loss
count. Default GA milestones are bounded by configured generation thresholds;
HPO trial counts below a new threshold do not imply a missing progress event.
Restoring surviving known pending records is possible; reconstructing previously
lost payloads from arbitrary terminal lines is not a supported recovery method.
