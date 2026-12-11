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
and authorized destination. Each process must receive these routing variables
before it starts; putting them only in a service's environment does not configure
experiments launched from another shell. Export the environment or use the
experiment's explicit dotenv provider. Producer records contain no bot token,
and the protocol transmits only the bot alias; the existing producer API still
resolves its bot credential to preserve configuration compatibility.

### Persistent user services

Install exactly one controlling service per role. The unit examples use
`APPROVED_USER_PORT`, `USER` and the established repository path as placeholders;
replace them before installation. On the coordinator, create
`~/.config/systemd/user/ddos-telegram-relay.service`:

```ini
[Unit]
Description=Durable Telegram relay
After=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/src/DDoS-Detector
EnvironmentFile=%h/.config/ddos-telegram/authority.env
ExecStart=%h/src/DDoS-Detector/venv/bin/python -m utils.telegram_relay serve --state-dir %h/.local/state/ddos-telegram-authority/relay --config %h/.config/ddos-telegram/relay.json --host 0.0.0.0 --port APPROVED_USER_PORT --cert %h/.config/ddos-telegram/relay.crt --key %h/.config/ddos-telegram/relay.key
Restart=on-failure
RestartSec=5
UMask=0077
TimeoutStopSec=60

[Install]
WantedBy=default.target
```

Bind to an approved private interface instead of `0.0.0.0` when available.
On each producer, create `~/.config/systemd/user/ddos-telegram-producer.service`:

```ini
[Unit]
Description=Durable Telegram producer transfer
After=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/src/DDoS-Detector
EnvironmentFile=%h/.config/ddos-telegram/producer.env
ExecStart=%h/src/DDoS-Detector/venv/bin/python -m utils.telegram_delivery serve --role producer
Restart=on-failure
RestartSec=5
UMask=0077
TimeoutStopSec=60

[Install]
WantedBy=default.target
```

Enable the applicable unit after configuration and planned cutover:

```sh
systemctl --user daemon-reload
systemctl --user enable --now ddos-telegram-relay.service
systemctl --user status ddos-telegram-relay.service
journalctl --user -u ddos-telegram-relay.service --no-pager -n 50
loginctl show-user "$USER" -p Linger
```

On producer hosts use `ddos-telegram-producer.service` in those commands.
The coordinator may run both units with separate environment/state roots.
No-login boot operation requires an existing user manager with lingering or
another verified host startup mechanism. If `Linger=no`, user-service enablement
alone does not prove boot-without-login recovery. Ask the host owner to authorize
that prerequisite if the account cannot enable lingering itself. Do not install
a duplicate cron job alongside an enabled systemd unit.

Where user systemd/lingering is unavailable but the host already supports user
`@reboot` cron, a user-managed fallback can start the same foreground command from
a private launcher that loads its explicit environment. Verify the host's cron
boot semantics and process supervision before relying on it. A detached `nohup`
process alone does not establish reboot recovery. Local sender recovery was
verified in a disposable Debian 13 ARM64 QEMU guest with user lingering: one
durably accepted event survived a forced guest reset, the kernel boot ID changed,
and the user service retried and confirmed delivery through a mock API without
an SSH or interactive login. No production host was accessed or rebooted. This
verifies that tested guest configuration; it does not establish the startup
configuration of another machine or a macOS host reboot.

For single-host local mode, omit every `DDOS_TELEGRAM_RELAY_*` variable, supply
an explicit local environment file, and use the producer unit template with
`ExecStart=... -m utils.telegram_delivery serve --role local`. Mac users can run
the same foreground service under an existing user LaunchAgent. No macOS service
is installed automatically; a GUI login LaunchAgent is not a powered-off or
pre-login availability guarantee.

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
