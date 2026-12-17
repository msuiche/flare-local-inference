# Flare serving quickstart

Run a prepared Hyperflare model core with the `flare` CLI, either on
[one machine](#single-machine) or on [a cluster through Orbit](#cluster-through-orbit).
A runtime core contains the prepared weights, kernels, CUDA graphs, and frontend
assets. Serving needs Flare and a compatible NVIDIA driver; Python, Ignition,
and the CUDA toolkit are not required.

These examples use Linux. Single-machine serving is also available through the
[Windows CLI and desktop app](docs/windows.md), distributed in
[binary releases](docs/packaging-and-release.md#binary-releases). Orbit commands
require a Linux build at the moment.

For Docker, see [the serving container](docs/packaging-and-release.md#serving-container).

## Before you start

1. Download Flare for your CPU architecture from a
   [binary release](docs/packaging-and-release.md#binary-releases), extract the
   archive, and put its `flare` executable on your `PATH`. Alternatively, install a
   [Debian package](docs/packaging-and-release.md#debian-package). Check the installation:

   ```sh
   flare --version
   flare run --help
   ```

2. Obtain a prepared core from its publisher, either as local files or from a
   Hugging Face repository containing Flare cores. A source Transformers
   checkpoint cannot be served directly. The core must match your GPU
   architecture, GPU count, topology, and available memory. Keep its primary
   `.safetensors` file, companion files, and any symlink targets together.

3. Have the publisher's public verification profile available. Repository
   downloads can prompt to import `publisher.json`; local cores can use
   `--publisher-keys /path/to/publisher.json`. On first use, review the signing
   fingerprint, publisher identity, and model license, then type the exact
   publisher namespace when prompted. Importing a key and approving execution
   are separate steps. See [publisher trust](docs/signing.md).

The commands below use example paths, hostnames, and repository names. Replace
them with your core and hosts. If you need to create a core, follow
[model preparation](docs/model-preparation.md) separately.

## Single machine

Run a core published on Hugging Face, such as Qwen3.8 Flash Next:

```sh
flare run local-inference-lab/Qwen3.8-Flash-Next-FLARE
```

Flare downloads the core if needed, detects compatible GPUs and their hardware
revision, selects the best fitting deployment, sizes KV and embedding storage
automatically, and starts the HTTP server on `http://127.0.0.1:8000`.
The [Qwen package](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-FLARE)
provides single-GPU variants for DGX/RTX Spark (`gb10`) and RTX PRO 6000 Blackwell
(`gb202`). If a revision contains several primary core files, add
`--filename FILE`; `--revision REVISION` selects a revision explicitly.

See [published cores](docs/cli-design.md#downloading-published-cores).

Alternatively, run a manually prepared or downloaded core in a terminal:

```sh
flare run /data/models/model.safetensors
```

If the local core's signing key is not embedded or already imported into
`trust.toml`, pass `--publisher-keys /data/models/publisher.json` once to
verify and import the publisher profile.

On multi-GPU hosts, Flare automatically skips incompatible display GPUs and
selects the widest feasible resident deployment across compatible GPUs
(preferring NVLink peer-to-peer subsets), failing explicitly if a compatible
lower-ordinal GPU is occupied. Pass `--gpus 0,1` or `--tensor-parallel N` to
override GPU placement or rank count explicitly. These flags do not repartition
weights or create a deployment.

When several deployments share a TP size, Flare selects a compatible one using
GPU capabilities, available device and host memory, and serving settings. To
select one explicitly, inspect the core with `flare inspect CORE --plain` and
pass its signed ID with `--deployment ID`. See
[deployment selection](docs/cli-design.md#32-native-serving-flags).

Wait for the HTTP listener, then run these commands in another terminal:

```sh
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"model","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

Point an OpenAI-compatible client at `http://127.0.0.1:8000/v1` with model name
`model`. Stop Flare with Ctrl-C in its serving terminal, or send SIGTERM, so
native GPU work drains before resources are released.

To accept requests from other machines, use `--host 0.0.0.0` and connect clients
to the serving host's address. Use `--api-key-file /path/to/api-key` to enable
authentication; clients then send `Authorization: Bearer KEY`. The file contains
the key itself. Serving has no authentication by default unless configured.

## Cluster through Orbit

This example serves a two-rank multi-host core on two DGX Sparks named
`spark1` and `spark2`. Each host runs one GPU rank under a Flare agent. A
controller runs the Orbit commands and can be a separate Linux machine without
a GPU. The HTTP API runs on rank zero's host.

Install compatible Flare builds on the controller and serving hosts, obtain a
core containing a two-host deployment, and configure the RoCE fabric according
to the [multi-host requirements](docs/multi-host.md#requirements), which specify
hardware, memory, transport libraries, and networking. Run
`flare doctor` on each Spark before launch; Orbit does not configure the fabric.

### Install and pair the agents

On **each serving host**, as the user who owns the model files, run:

```sh
flare agent install
systemctl --user status flare-agent
```

Installation copies Flare into the user's agent directory, enables the systemd
user service, requests login lingering, and prints a fingerprint and a one-time
pairing code. The default agent listener is TCP port 29900.

Updating the CLI does not update installed agents. For agent upgrades and
protocol compatibility, follow
[agent setup and pairing](docs/orbit.md#agent-setup-and-pairing).

Use `spark1` as the **controller** for this example. Pair both hosts, including
its own agent, using the code each host printed:

```sh
flare orbit pair spark1 --code CODE_FROM_SPARK1
flare orbit pair spark2 --code CODE_FROM_SPARK2
```

Compare the reported fingerprints with those printed on the hosts. A paired
controller can run code as the agent user. Pairing records the nodes in
`~/.config/flare/orbit.toml` on the controller.

The pairing address must be reachable from the controller. Orbit records the
agent's reported hostname as its node name; these examples assume those names
are `spark1` and `spark2`. Use the names printed by pairing if yours differ.

Add this cluster definition to that file, using the node names recorded during
pairing:

```toml
[cluster.sparks]
nodes = ["spark1", "spark2"]
```

Check that both agents are reachable:

```sh
flare orbit status --cluster sparks
```

`sparks` is the cluster name, and `spark1` and `spark2` are node names. A
cluster defines candidate hosts for placement. A serving group is one model
instance and all its rank processes, managed together under a name supplied
with `--name`. The commands below name the group `model`. The separate
`--served-model-name model` sets the model name advertised to API clients;
it does not name the Orbit group.

### Launch the model

For a published Nemotron 3.5 Super VL core, select the two-rank deployment
explicitly. This example requires the repository's `gb10` revision to provide
a two-host TP2 deployment:

```sh
flare orbit run local-inference-lab/Nemotron-3.5-Super-VL-120B-A12B-FLARE \
  --revision gb10 --tensor-parallel 2 \
  --cluster sparks --name model --persistent --served-model-name model \
  --host 0.0.0.0 --port 8000
```

Orbit downloads repository cores on a candidate node; a separate
`flare download` command on the controller is unnecessary. `--tensor-parallel 2`
explicitly selects the prepared TP2 size. When several deployments share that
size, Orbit selects one that fits the candidate hosts and serving settings;
use `--deployment ID` only when you need a specific prepared variant. See
[core sources](docs/multi-host.md#core-sources) for repository and file selection.

Alternatively, if you prepared or downloaded the core manually, specify its
primary file. For `/data/models/model-tp2.safetensors` on `spark1`, run from the
controller:

```sh
flare orbit run spark1:/data/models/model-tp2.safetensors \
  --tensor-parallel 2 \
  --cluster sparks --name model --persistent --gpus 0 \
  --host 0.0.0.0 --port 8000 --served-model-name model \
  --publisher-keys /path/on/controller/publisher.json
```

The verification profile path is on the controller. The `spark1:` prefix
identifies a core already on that paired node; the controller does not need a
local copy. Orbit places the ranks and starts them through the agents. Rank
zero receives the complete core if needed, and peers fetch their required
data. Each rank uses GPU 0 on its own host.

Choose one launch command. To switch cores under the same saved group name,
stop the running group first, then launch the other core with `--persistent`
to update its saved configuration. Settings omitted from that command retain
their saved values.

Inspect the printed placement to find rank zero. With this two-node list and
two eligible hosts, `spark1` is rank zero. In another terminal, check its API:

```sh
curl --fail http://spark1:8000/health
curl --fail http://spark1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"model","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

Point clients at `http://spark1:8000/v1`. To require a bearer key, add
`--api-key-file /path/on/spark1/api-key` to the Orbit launch. The key file must
exist on rank zero's host; supply the key in client requests.

### Monitor and stop

The launch attaches to the group. Ctrl-C in that terminal stops it. Add
`--detach` to the launch command to return after process startup instead.
From the controller:

```sh
flare orbit ls --cluster sparks
flare orbit dashboard --cluster sparks
flare orbit attach model --cluster sparks
flare orbit stop model --cluster sparks
```

Ctrl-C during `orbit attach` only detaches; use `orbit stop` to stop the group.
Disconnecting the controller leaves ranks running. Each launch has a unique ID,
shown by `orbit ls`; use that ID to distinguish runs sharing a group name.

### Restart with saved settings

Both launch examples use `--persistent` to save the `model` group in the
controller's `~/.config/flare/orbit.toml`. The definition retains the core
reference, candidate nodes, GPU constraints, serving options, and publisher
settings. After stopping the group, restart it from the same controller without
repeating those settings:

```sh
flare orbit run --name model --detach
```

You do not need to repeat `--cluster sparks`: the definition retains candidate
nodes. `--detach` returns after process startup; check `/health` before sending
requests. Omit `--detach` to stay attached. Persistence saves settings but does
not automatically restart serving after failure or reboot.

For a one-run override, supply only the changed settings:

```sh
flare orbit run --name model --port 8001 --detach
```

Stop the running group before launching it again. Overrides affect that launch
only; add `--persistent` again to save the changed settings for future starts.
To remove a stopped group's saved definition and retained run history:

```sh
flare orbit rm model
```

Removal leaves cached cores in place and requires all paired nodes to be
reachable. Saved definitions belong to the controller; another controller
needs the corresponding Orbit configuration to reuse them. See
[persistent groups](docs/orbit.md#persistent-and-ephemeral-groups) for details.
For placement, caching, and protocol details, see the [Orbit reference](docs/orbit.md).
