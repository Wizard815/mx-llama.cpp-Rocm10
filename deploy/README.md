# Deploying the gfx906 llama.cpp image and the containers around it

The files at the repository root (`Dockerfile.mx-llamacpp-ssh`,
`docker-compose.yml`, `entrypoint.sh`, `fixup-gfx906.Dockerfile`,
`gfx906-rocm10.Dockerfile`) are a snapshot of what `/mnt/user/appdata/mx-llamacpp`
holds on the box today: the ssh container, and the two Dockerfiles that build the
llama.cpp image it runs on.

The directories here are the next versions. They overlap deliberately, so deploy
one of them into a given directory, not two.

## Which one

| directory | container | base image | what it changes |
|---|---|---|---|
| `mx-llamacpp-logs-only/` | `mx-llamacpp-ssh` (2222) | `zenth815/mx-llama-rocm10-gfx906:latest` | `sshd -D -e` and the `serve` wrapper put sshd and hand-run `llama-server` output on the container console, plus a log volume readable from the host. Pulls the base from Docker Hub and its compose drops the `name:` and `image:` pins, so the built image is renamed from `mx-llamacpp-mx-llamacpp-ssh:latest`. |
| `self-build/` | `mx-llamacpp-ssh` (2222) | `mx-llama-rocm10-gfx906:local` | Compiles llama.cpp for gfx906 from this repository instead of pulling the Hub image. Stage 2 keeps the box's current `FROM mx-llama-rocm10-gfx906:local` and adds the `serve` wrapper; the ROCm and HF environment moves into stage 1. |
| `mx-llamacpp-gui/` | `mx-llamacpp-gui` (8643) | `llama-swap-rescan:local` | llama-swap becomes PID 1 with sshd alongside, so the proxy log and every child `llama-server` log reach `docker logs` and the GUI on 8643. This compose declares the healthcheck the ssh image never had, which is where the `(unhealthy)` status comes from. |

`serve.sh` exists because a `llama-server` started by hand inside tmux writes to
the container's pty, and `docker logs` reads only PID 1's stdout/stderr. The
wrapper tees to a log file and to `/proc/1/fd/1`.

## Who can reach the ports

Every compose here publishes its ports on `${MX_BIND:-0.0.0.0}`. sshd takes
keys only (`PermitRootLogin prohibit-password`), but `llama-server` on
8000-8002 and the llama-swap GUI on 8643 have no key, so anyone on the network
can use or unload models. Set `MX_BIND` in `.env` to `127.0.0.1` or to the server's LAN
address, then `docker compose up -d`. Check first that Argos is set to
`mx-llamacpp-ssh:22` (ai_net) and not `<server IP>:2222`, or it loses the box.
When something on another PC uses
`ssh -p 2222` or port 8000, keep it reachable from there: the LAN address, not
`127.0.0.1`. A `llama-server` started by hand can also take `--api-key <key>`.

## Deploying `mx-llamacpp-logs-only`

```bash
cd /mnt/user/appdata/mx-llamacpp
cp .../deploy/mx-llamacpp-logs-only/{Dockerfile.mx-llamacpp-ssh,entrypoint.sh,serve.sh,docker-compose.yml} .
mkdir -p logs
docker compose up -d --build
docker logs -f mx-llamacpp-ssh
```

Inside the container, use `serve` instead of `llama-server` so the child's output
follows the same path:

```bash
ssh -p 2222 root@192.168.20.5
serve -m /app/models/HFCache/hub/.../model.gguf --port 8000 -ngl 99
```

## Deploying `self-build`

Stage 1 builds the image the ssh layer sits on. The Dockerfile expects to live in
`.devops/`, which is where this repository keeps its Dockerfiles:

```bash
# 1. build llama.cpp for gfx906
cp .../deploy/self-build/Dockerfile.mx-llama-rocm10-gfx906 .devops/mx-llama-rocm10-gfx906.Dockerfile
docker build -f .devops/mx-llama-rocm10-gfx906.Dockerfile -t mx-llama-rocm10-gfx906:local .

# 2. rebuild the ssh layer (entrypoint.sh and serve.sh come from
#    mx-llamacpp-logs-only/ above)
cp .../deploy/self-build/Dockerfile.mx-llamacpp-ssh /mnt/user/appdata/mx-llamacpp/
cd /mnt/user/appdata/mx-llamacpp && docker compose up -d --build

# 3. rebuild llama-swap on top of it, from the llama-swap-rescan checkout
docker build -f docker/llama-swap-source.Containerfile -t llama-swap-rescan:local .
```

`deploy/self-build/README.md` has the reasoning behind the ROCm base, including
why it is the `Wizard815/TheRock-gfx906` tree rather than a stock ROCm tag.

## Deploying `mx-llamacpp-gui`

```bash
mkdir -p /mnt/user/appdata/mx-llamacpp-gui
cp .../deploy/mx-llamacpp-gui/* /mnt/user/appdata/mx-llamacpp-gui/
docker compose -f /mnt/user/appdata/mx-llamacpp-gui/docker-compose.yml up -d --build
```

Three things to know before starting it:

- It maps **only `8643`** (the GUI). The ssh container already holds 2222 and
  8000-8002, and a second bind on one of those fails the start outright with
  `Bind for 0.0.0.0:2222 failed: port is already allocated`. Use
  `docker exec -it mx-llamacpp-gui sh` for a shell instead.
- Copy the config in before the first start:
  `cp deploy/mx-llamacpp-gui/config.yaml /mnt/user/appdata/mx-llamacpp/config.yaml`.
  A bind-mounted *file* that does not exist is created as a **directory**, and the
  container then fails confusingly. That file is the tuned config with the
  `odysseus:` and `routing:` blocks removed: this container does not mount
  Odysseus' state directory, and its `/app/config.d` starts empty (a routing group
  naming a model with no config blocks startup, and the fragments only appear
  after the first listing or `POST /api/models/rescan`). Add the routing block
  back once `config.d` is populated if you want the same group policy here.
- Both llama-swap containers share the two MI50s, so run this one as a sandbox —
  under load the two will contend for VRAM with the production container.

## Security notes

- **Images built before 2027-01-01 may hold secrets.** The base image is built
  with `COPY . .`, and `.dockerignore` did not list `ssh/` or `.env`. If the
  sidecar had run before a rebuild of the base image, the sshd host private
  keys, `authorized_keys.d` and `.env` ended up in `/src` of that image and of
  every image built from it. Do not push or share such an image. If one was
  pushed, delete `ssh/host-keys/`, restart the sidecar to make new host keys,
  and use Argos's "forget host key" for that server. Rebuild the base image
  after pulling this change.
- **`ggml-rpc-server` has no authentication.** It is in `/app` for multi-PC
  use. Start it bound to a trusted LAN address or the Docker network, never
  `-H 0.0.0.0` on a port the compose file publishes, and set `MX_BIND`.
- **The GUI container (`8643`) has no login.** Set `MX_BIND=127.0.0.1` or a
  LAN address in `.env` unless every device on the network may unload models
  and read logs.
