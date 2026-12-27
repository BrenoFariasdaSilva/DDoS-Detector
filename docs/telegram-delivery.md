# Durable Telegram delivery

Enabled experiment notifications first commit to a private host-local outbox.
Acceptance means surviving local storage contains the event; it does not mean
Telegram delivered it. Experiments do not wait for network calls or retry delays.
Keep the delivery service running independently of experiments so it can recover
from a killed detached worker, logout, restart, and a final deferred message.

## When an experiment cannot use Telegram

Scientific Make targets prepare services before launching the script. If Telegram
provider selection, validation, registration or service startup fails, the launcher
reports a warning and continues that run with messaging and remote control
disabled. Detached logs also record the warning. The private checkout settings
stay unchanged. The next independent launch tries Telegram again. Explicit
`make services-setup` remains a strict diagnostic.

A shared producer waiting for a verified route can still queue messages. If
the provider itself is unsafe, no new message is accepted and the run cannot
fall back to an independent sender or poller. The disabled state follows
workers and authenticated recovery. Existing queue files remain intact.
A busy writer can delay each producer lock attempt by up to one second.
A warning distinguishes a rejected enqueue from a delayed dispatch of an
already durable message.

Dependency, configuration, required boot recovery, scientific validation and
experiment failures still propagate. Recovery of an existing run still checks
its original provider fingerprints. An altered or missing authenticated input
requires reconciliation.

## One authority per bot

Single-host mode uses a local sender. Every process and worktree for the same
account, bot and destination shares its configured state directory. Bot-wide
request ownership and cooldown span destinations on that host. Other user
accounts and independent hosts must use the relay; local locks cannot coordinate
independent filesystems. Do not use these local files on NFS.

For multiple hosts, elect or designate one reachable relay. Every participating experiment,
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

## Automatic peer recovery during experiment launch

For a shared Linux checkout with valid registration settings, run the usual
experiment target, for example `make stacking` or `make dataset-descriptor`.
The dependency step selects the producer before launching the experiment.
The existing `make dataset_descriptor` spelling remains available.
The checkout file stays unchanged. Existing local delivery and explicit
service providers retain their established behavior.

### Joining an existing shared group

On a Linux checkout that already has a bot token, chat ID and
`DDOS_TELEGRAM_CONTROL_MODE=shared`, the ordinary experiment launch can
create a producer without a registry URL, bearer, registry certificate,
transfer file or separate registration command. A private chat defaults to
its own user ID. Group chats require the existing explicit
`DDOS_TELEGRAM_AUTHORIZED_USERS` list. The participants must agree on the
bot, chat and ordered sender list. A token and chat alone retain legacy
local behavior. Partial registry settings never select this discovery path.

The producer prepares its private outbox before discovery. It listens for
an authenticated announcement from a participant with a committed owner
record, verifies that record and pins the relay route. A producer can
forward that authenticated announcement. The public registry certificate
and MAC-authenticated route travel with it. Neither the registry bearer nor the
enrollment key travels on the network during discovery. Treat all holders
of the bot credentials as trusted group members. Use one ownership history
per bot. Discovery cannot distinguish two independently created groups
sharing the same credentials.

If every participant starts with only a shared seed, nobody can prove
exclusive ownership. They queue until a verified route appears. The
experiment continues. This path does not bootstrap a new authority or
replace an existing enrollment. A committed group still needs a reachable
relay for delivery.

### Recovering registration

If a new producer cannot read the initial registry because of a transport
outage, setup reports `QUEUED` and installs a supervised producer. The
experiment can proceed once local storage and user services are ready.
The producer keeps the same queue, producer identity and recovery manifest
when a route becomes available. If a claim or its verification loses a
response, the producer retains the exact candidate and retries the original
registry in the background. An announcement cannot settle a pending write.
Only a matching committed claim allows the candidate to start a relay.
A different winner leaves the candidate as a producer. Inconsistent
private state and rejected credentials disable Telegram for the affected
experiment.

Running producers with a committed election record announce the relay
address, public TLS certificate and bot alias on private IPv4 interfaces.
The announcement uses link-local multicast scope (TTL 1, 239.255.71.38,
UDP port 45738). Hosts on that network can observe those route details.
An authenticated group tag protects the announcement. Tokens, enrollment
keys, chat IDs and messages stay out of discovery. Only mutually trusted
participants should have group credentials. A waiting producer validates
the announcement before pinning it and verifies TLS when connecting.
A different announcement cannot replace an existing pin. Network segments
that block multicast can still use the original registration endpoints.

The service retries the original registry in the background. A restored
empty registry can serialize the first claim, including after a failed
startup. No machine gains polling authority from a timeout or the number
of peers it sees. When **no member has an owner record and the original
registry is unavailable**, messages remain queued indefinitely. A new
group still needs a common first claim. This recovery path does not move
the authority database or replace an unreachable owner on a different host.

After connectivity returns, queued work retries automatically. The
`peer_route` status reports `waiting` or `pinned` for a deferred producer.
A route alone says nothing about polling health. An expired idle control
session can rejoin with a fresh target after confirmed closure. An
unacknowledged command still requires reconciliation.

## Automatic first start with one private registry

Choose one trusted Linux server or Mac with a stable private address for
registration. The registry records the winner. The relay polls Telegram.
Hosting the registry does not by itself select a relay. To use the same Linux
account for both, run step 3 there first in a second SSH session. Verify relay
health before configuring other accounts. Leave the foreground command running
until all accounts have joined. Both registry targets use the checkout virtual
environment directly, so they can run before service setup.

Use the same reviewed checkout and virtual environment on each account.
Stop legacy pollers and complete the cutover checks below first. Use private
local storage, a user systemd manager with linger on Linux, and OpenSSL with
support for `-addext`. Participants must reach the relay and, during enrollment,
the registry on their private IPv4 addresses and generated TCP ports.
The software does not configure routing or firewalls.

1. **Start on the designated registration host only** for a new group or
   an existing installation on that host.

   ```sh
   make telegram-registry
   ```

   For a new group the checkout needs an owned mode 0600 regular `.env`
   with the bot token and numeric chat ID. Set `DDOS_TELEGRAM_AUTHORIZED_USERS`
   for group chats. Private chats default to the owner. The command creates
   the TLS key, certificate, random credential, private endpoints and empty
   database once. It atomically installs the registration fields, preserving
   unrelated assignments including `ZENODO_ACCESS_TOKEN`, comments and line
   endings. Subsequent starts reuse the checkout settings and private state in
   `~/.config/ddos-telegram-registration/`. Offline preparation with
   `make telegram-registry-prepare` remains optional for fresh groups.

   **Moving an unused registry** requires authorization from the original
   database. A timeout cannot establish that the bot has no owner. If the
   new checkout already names another registry, stop the original listener
   and run this once **on the original host**. Replace the example target
   with the destination account and private IPv4 address.

   ```sh
   make telegram-registry TARGET=user@private-ip
   ```

   SSH must reach the trusted destination with a verified host key, the
   updated checkout in `~/DDoS-Detector`, and matching old Telegram settings.
   The destination prepares locally and checks its checkout before requesting
   authorization. The original database rejects a move if an owner already
   exists. Otherwise it permanently blocks claims before releasing signed permission
   for that destination. No checkout file, private key or database is copied.
   Leave the session open until enrollment finishes. Future starts use plain
   `make telegram-registry` directly on the destination.

   If interrupted before authorization, repeat the identical command on the
   original host. Once authorized, retry directly on the destination. Keep
   both registry directories and any `.pending` state. Never restore a
   pre-retirement snapshot or initialize the same bot as a fresh group.
   Check for legacy pollers and pins on every machine. Local checks cannot
   detect an independent installation with only the bot credentials.

2. **Enroll the intended relay first** using step 3 on the destination.
   Wait for healthy polling before joining any producers. After a move,
   run this in each unregistered producer checkout with matching previous
   settings and trusted SSH access to the destination.

   ```sh
   make telegram-registry-join TARGET=user@private-ip
   ```

   This verifies the successor and its elected relay, updates the registry
   route and runs service setup. For a fresh group securely provision only
   the seven Telegram assignments from the host's private registration
   transfer file `~/.config/ddos-telegram-registration/.env` into the
   producer checkout, then use step 3. Never distribute other credentials,
   private keys or Linux state. Only use current settings. Each trusted
   recipient can enroll machines. Keep checkout files mode 0600.

3. On each Linux host, including the first, register without starting an experiment

   ```sh
   make services-setup
   ```

   Experiment targets also prepare services automatically before launch.
   The first eligible account to commit its claim in the registry database becomes
   the relay and a producer. Concurrent candidates read the same winning claim.
   Setup prefers the private SSH destination if active locally, otherwise it
   requires a single active private IPv4 address for a candidate. The registry
   checks the authenticated claim but cannot prove peer reachability. Check
   service status and delivery as described below. Stop registration with
   Ctrl-C after all new accounts have joined. Repeat step 2 for future hosts.

After setup, use a shell without exported Telegram settings in the same
checkout. These commands resolve the pinned producer locally without contacting
the registration host or starting a poller.

```sh
venv/bin/python -m utils.telegram_delivery --env-file .env status
venv/bin/python -m utils.telegram_delivery --env-file .env logs
systemctl --user list-units --all '*telegram*'
```

On the winning host, also verify polling health with

```sh
venv/bin/python -m utils.telegram_relay control-status --state-dir "$HOME/.local/state/ddos-telegram-authority/relay"
```

Use the same `--env-file .env` prefix for a deliberate retry after inspecting
the original item. The checkout file is for registration. Never source it or
pass it directly to notification clients. Raw submissions without a resolved
producer are rejected before queue acceptance. Use the Make experiment targets
for this mode. Direct script invocations including standalone `--send-test`
require a resolved producer environment.

Setup pins the result under `$XDG_CONFIG_HOME/ddos-telegram/election` (default
`~/.config/ddos-telegram/election`) by machine and account. Keep the checkout
file and local settings intact. Registered accounts can resume without the
registry process. Keep the relay host and user services online for delivery
and polling. A new producer can wait for an authenticated route in the background. If setup was interrupted,
retry with the same state and registry. Setup reserves the saved TCP port
through the claim. If the address is no longer local or the port is busy, restore
the address or free the port before retrying. A conflict can still occur between
release of the reservation and systemd startup. If the winner fails after committing,
repair it in place. Other hosts never take over on timeout. Never start a second
registry or restore an empty or stale database while an owner might exist.

Keep a consistent private backup of the registration directory and winning
host state. Generated certificates last 365 days. Plan a coordinated cutover
before expiry or address changes. There is no automatic renewal, owner
replacement or migration from a manual provider. Follow the rollback guidance
below and verify the old owner has stopped before establishing a new group.

### When setup reports BLOCKED

Read the JSON output immediately above the Make error. The stage identifies
the failed step. For registry connection errors, `attempts` numbers endpoints
from 1 in the order listed in `DDOS_TELEGRAM_REGISTRY`. Keep addresses, tokens,
certificates and the contents of private files out of support requests.

| Observation | Next step |
| --- | --- |
| Connection refused or timeout | On the prepared registration host, run `make telegram-registry` if stopped. Keep the terminal open. If it is already running, verify the configured port, VPN, routes and incoming firewall permission. A timeout alone does not identify the cause. |
| Name resolution failed or no route | Verify the joining account can resolve and reach the configured private host. |
| TLS or certificate verification failed | Check the registry certificate, endpoint, clocks and expiry. Keep certificate verification enabled. |
| Registry refused authentication | Compare the bearer credential privately with the current registration group. A running registry logs individual requests as `REJECTED` and continues listening. |
| Owner authentication or candidate mismatch | Restore the matching group settings and original state. Stop if ownership is uncertain. |
| User service preflight or installation failed | Check `systemctl --user is-system-running`, `loginctl show-user "$USER" -p Linger` and the relevant unit journal. |

After correcting the cause, retry `make services-setup` on the joining host.
A lost reply to a claim can mean the registry already committed it. Keep the
candidate and retry against the same database. Never use preparation as a
retry, delete a pin or start another registry. Normal experiment targets
already invoke setup. Registered accounts can read queue status offline.

## Alternative with a designated Linux authority

Use this option for a new installation on a trusted private network. Every
producer receives the same Telegram-only `.env`. A single designated authority
generates its address, port, bot alias, TLS certificate and enrollment key.
Identical credentials alone cannot elect an authority across isolated machines.
No producer scans the network or promotes itself when the relay is unavailable.

1. On the workstation, run the following once from the checkout containing the
   private, mode 0600 source file. It stays unchanged. The export contains only
   the bot token, numeric chat ID and shared-mode marker.

   ```sh
   venv/bin/python -m utils.telegram_setup export
   ```

2. Transfer `~/.config/ddos-telegram-seed/.env` securely to a fresh checkout
   as `.env` on **one** designated Linux authority. Preserve mode 0600. Use
   the same reviewed source on every host. Complete the cutover checks below
   before starting any service. From the authority checkout run

   ```sh
   venv/bin/python -m utils.telegram_setup authority
   make services-setup
   venv/bin/python -m utils.telegram_relay control-status --state-dir "$HOME/.local/state/ddos-telegram-authority/relay"
   ```

   A positive private chat ID authorizes that user. For a group, append
   `--user NUMERIC_USER_ID` to the authority command once per trusted sender.
   An absent group allowlist blocks setup. The bootstrap needs OpenSSL and
   exactly one active RFC 1918 IPv4 address. It selects an available port
   once and records it. Verify the chosen address and port are stable and
   reachable from the producers over the approved network. For ambiguous
   interfaces, existing installations or fixed network policies use the
   manual procedure below. Setup refuses to replace an existing configuration.
   Check for a fresh successful poll before starting producers.

3. Copy **only** the new
   `${XDG_CONFIG_HOME:-$HOME/.config}/ddos-telegram/transfer/.env`
   from the authority over a trusted channel to the checkout on each producer,
   preserving mode 0600. Do not distribute the seed as the producer file,
   the authority directory, its private key or a producer's state directory.
   To run experiments on the authority too, use this same transfer file
   in place of its checkout seed after preserving the seed privately.
   Run the usual installation or repeat service setup from each checkout.

   ```sh
   make services-setup
   venv/bin/python -m utils.telegram_delivery --env-file .env status
   ```

   Use the normal Make experiment targets. The first setup creates a private
   account credential under `~/.local/state/ddos-telegram` keyed by machine
   identity and UID. Subsequent runs reuse it. Portable queues use the home
   state directory regardless of inherited XDG settings. Back up both identity
   and queues. Restore missing state before retrying uncertain deliveries.

The portable file grants bot access and enrollment for its configured chat.
Any holder can create new producers, so distribute it only to trusted accounts.
The relay verifies the private host credential and enrollment proof over TLS,
and binds each session to that producer. Automatic sessions share a 512-active-session
limit per bot. Use the manual option for independently revocable credentials.
Plan coordinated renewal before the one-year certificate expires. To rotate
the group key, pause producers, preserve journals, replace the enrollment
key in the authority provider and all transfer copies together, reconcile
boot provider fingerprints, and restart the roles deliberately. Keep the
same endpoint and host identity to retain the existing producer namespace.

## Manual non-root Linux setup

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
      "default_chat_id": "DESTINATION_ID",
      "control_users": {"DESTINATION_ID": ["AUTHORIZED_USER_ID"]}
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
DDOS_TELEGRAM_CONTROL_MODE=shared
PTB_TIMEDELTA=true
```

Host B uses `DDOS_TELEGRAM_RELAY_PRODUCER=host-b`. Both hosts use the same alias
and authorized destination. The experiment Make targets automatically load the selected producer environment before
launching the original script, so routing does not depend on the calling shell.
Direct `python script.py` invocations bypass Make. Use the guarded launcher below
for automatic boot replay. Shell-only routing without a captured private provider
blocks boot replay to prevent local polling after a reboot. Producer records contain no bot token,
and control requests bind the alias to a keyed digest of the request. The existing producer API still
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
installed units produce a blocked result during explicit service setup. Boot recovery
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

For automatic registration use the checkout commands in the first-start section.
For manual providers, run the following from the repository root with the
selected role's environment configured.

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

One fixed relay per bot owns all its chats. Each top-level stacking controller
opens an outbound HTTPS connection to that relay to register, pull and acknowledge
commands. Workers, detached outbox drainers, HPO and recovery notifications never
register. No public client port, shared filesystem or running laptop is needed.
A token grants access to Telegram but provides no coordination between independent
machines. Only the designated relay may use that token for polling. Treat every
machine with the bot credential as trusted with the bot itself.

### Start and verify

Use the private files above on the authority and on each SSH host. Replace the
destination and sender placeholders with **numeric IDs as strings**. For a group,
use the signed group ID and list each permitted individual sender under that chat.
Authorize only trusted hosts in `destinations`. Each producer authorized for that
bot and chat can register its own sessions. Give every host a different secret.
Enable normal message delivery to the bot in that chat before testing.

On the authority, after the cutover checks below, start the service and check
for a fresh successful poll. Replace USER and use the same absolute state root
as in authority.env.

```sh
cd "$HOME/src/DDoS-Detector"
make services-setup
systemctl --user list-units --all '*telegram*'
venv/bin/python -m utils.telegram_relay control-status \
  --state-dir /home/USER/.local/state/ddos-telegram-authority/relay
```

A healthy result has `relay_running=true`, one `ok` poller per enabled token
and a Unix `last_success` less than 60 seconds old. During startup, cooldown,
poll failure or stale health this check returns nonzero. The report includes
historical bot fingerprints. Reconcile retired tokens separately. Inspect the
printed unit using `journalctl --user -u UNIT -n 100`. Check pending, offered,
uncertain and expired counts, queue disk usage and offline registrations.

On **each** producer (host-a and host-b), use its own producer.env, trusted
certificate and secret. Set `telegram.enabled: true` in config.yaml. Keep the
checkout's private .env consistent with the selected provider when verification
is enabled. With environment-only credentials use `telegram.verify_env: false`
and remove conflicting Telegram settings from any checkout .env. Use the same
reviewed release on all participants. The following starts a normal experiment
only on the last line. Supply the usual dataset and experiment options.

```sh
cd "$HOME/src/DDoS-Detector"
chmod 600 "$HOME/.config/ddos-telegram/producer.env" "$HOME/.config/ddos-telegram/producer.secret"
make services-setup
venv/bin/python -m utils.telegram_delivery --env-file "$HOME/.config/ddos-telegram/producer.env" status
venv/bin/python -m utils.service_setup run-experiment ./stacking.py
```

On Linux the guarded launcher selects the private provider. Repeat the final
command in other terminals for independent jobs with their own normal work
locations. For a supervised foreground service instead of automatic setup, run
**only** the matching command below, with no existing unit for that role.

```sh
venv/bin/python -m utils.service_setup run-telegram --role relay --env-file "$HOME/.config/ddos-telegram/authority.env"
venv/bin/python -m utils.service_setup run-telegram --role producer --env-file "$HOME/.config/ddos-telegram/producer.env"
```

### Address commands and reconcile failures

Wait for the registered target notice. Allow at least one full second after
registration and keep the authority clock synchronized. Use the exact target
from that run, for example `skip execution=ABC@0123456789abcdef0123456789abcdef combination=7`.
The metadata form also accepts that target. Short IDs work only when unique in
the chat's retained history. A restart, including recovery, has a new session
even if the scientific execution ID is unchanged. Other text fans out to runs
registered before the message timestamp and still open when the update commits.
Stacking consumes only its existing skip grammar during feature-process scheduling.
Other text has no stacking effect. Unauthorized senders and chats receive no reply.
Same-second messages cannot safely establish membership. Wait and retarget if rejected.

The relay commits each batch, its recipient list and next offset together.
Each run has one outstanding delivery. A disconnected run can reconnect within
24 hours of its last heartbeat. Clients stop releasing queued commands one minute before that deadline. After 60 seconds it is reported offline. A
finish or expiry marks pending work expired and offered work uncertain. Inspect
`control_deliveries` in relay.sqlite3 and the private producer *.control.sqlite3
`deliveries` table by session and update ID. A dispatched row alone cannot prove
application. Compare the combination registry, cancellation logs, durable reply
and experiment results before deciding whether a fresh command is needed.
Never copy a pending skip onto a replacement plan. Acknowledgement records
consumer completion and local acceptance of a requested reply. Cancellation
acceptance does not prove worker termination. Relay acceptance and Telegram
confirmation remain separate. Keep both journals private as they contain
commands and identifiers. Retain backups and provision disk for retained history.
Storage failure can stall progress without permitting an offset advance.

### Automatic polling succession

Local listeners and relay pollers use the same per-token account lock under
the account database home in `.ddos-detector-poll`. Changing a chat, temporary
directory or state root cannot bypass this lock. Existing bus, relay state
and polling locks remain in use. Cooperating processes require a filesystem
with reliable local locking. Older binaries and other accounts or hosts
do not share this guarantee.

A relay supervisor retains its locks while joining a stopped polling worker.
It retries unavailable storage and starts a successor from the durable offset
only after confirming the same database, a recognized health state and no
outstanding request. Shutdown, changed state, a conflict or an unresolved
poll blocks that succession. A local follower can acquire ownership when the
old listener has finished and released its locks.

A graceful stop joins outstanding polls. On whole-process restart after an
unanswered request, recovery waits 16 seconds before repolling
to outlast the five-second Telegram poll and bounded transport delay. This
requires bounded request arrival and server expiry. Independent state roots,
unbounded delays or another deployment cannot be fenced by these locks.
A partition never elects a new remote owner. Producers keep retrying the
pinned endpoint. A conflicting webhook or external poller stops that poll
loop. The conflict stays blocked across restarts. Confirm the external owner has
stopped or the webhook owner has completed a deliberate migration. Stop the
relay, use its reported eight-character fingerprint, then restart and check
health. Never drop pending updates.

```sh
systemctl --user stop UNIT
venv/bin/python -m utils.telegram_relay clear-conflict \
  --state-dir /home/USER/.local/state/ddos-telegram-authority/relay --fingerprint FINGERPRINT
systemctl --user start UNIT
```

Telegram retention limits recovery during prolonged outages.

### Offline acceptance on macOS

From the repository root with pinned core and development dependencies and
OpenSSL available, run `make telegram-queue-test`. The process suite uses
temporary host homes, synthetic credentials, loopback TLS and a fake Bot API.
Expect a forced conflict in the isolated legacy case and none among shared
clients. Check six runs, including repeated local IDs and a stalled receiver,
then the crash, authorization and retry cases. No production rollout is tested.

### Other supported roles

Without relay settings or shared intent, one host retains its local authenticated
bus. For an explicit dedicated bot, set a distinct
`DDOS_TELEGRAM_CONTROL_API_KEY` per host and omit `DDOS_TELEGRAM_CONTROL_MODE`.
Keep outbound routing unchanged. Omit `control_users` for outbound-only relay
bots. A producer without a dedicated key always uses shared control and cannot
elect itself during a relay outage. Missing **all** routing settings and the
mode marker is indistinguishable from intentional local operation. Keep the
marker with each shared producer and never start an unconfigured checkout.

## Safe cutover, migration and rollback

Do not interrupt active experiments for this change. Plan the cutover when the
user can stop/restart workloads normally. Already-running Python processes keep
their old code and configuration; pulling a revision does not upgrade them.

The legacy listener is a thread inside the experiment. Stopping the outbound
unit does not stop it. There is no supported remote hot reload. Let old jobs
finish or use an existing application-owned listener shutdown that also stops
all takeover attempts. If that cannot be guaranteed, defer cutover. Disable old
automatic relaunches during maintenance, drain and verify all receipts, then
stop the exact old units with `systemctl --user stop UNIT`. Confirm every old
poller has exited before starting a relay, including after rollback. On transfer,
fence the old machine first, wait for outstanding requests to expire and restore
the complete consistent private state at the same paths before starting once.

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
