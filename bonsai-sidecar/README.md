# Bonsai sidecar

PrismML llama.cpp fork (branch `prism`, commit in `PRISM_COMMIT`) built for gfx906 with HIP,
run in its own container next to mx-llamacpp-ssh. Argos starts models in it over SSH (backend `bonsai`).
The one-binary merge into this fork was abandoned (branch `mx-llamacpp-bonsai-wip`).

Rebuild:
1. Base image: `docker build -f .devops/mx-llama-rocm10-gfx906.Dockerfile -t mx-llama-rocm10-gfx906:local .`
2. Check out https://github.com/PrismML-Eng/llama.cpp at `PRISM_COMMIT`, then build inside the base image
   with `build.sh` (source mounted at /src, output at /out; binaries land in /out/build/bin).
3. Copy the contents of build/bin into `bin/` here (not committed), and add `ssh/authorized_keys.d` and `ssh/host-keys` (not committed).
4. `docker compose build && docker compose up -d`
