# Handoff: mx-llama.cpp-Rocm10

For any model or person picking this repo up without the earlier chats. Written 2026-12-24. Code and docs in this repo win over this page when they differ.

llama.cpp fork tuned for the MI50 (gfx906), used by Argos.

## Read first
- **Read the longer notes too:** this repo's branch `handoff` has its own `HANDOFF.md` with branches, build steps and ordered tasks.
- `AGENTS.md`: layout and rules.
- Handoff share: `memory/servers-and-fans.md`, `files/mx-llama/`.

## Where things stand
- Default branch is `master`. PR 21 was merged on 2026-12-24.
- Branch `handoff` is `master` plus draft PRs 12 (prefill) and 14 (decode switches). **That mix has never been compiled.** Don't deploy it.

## Next steps
- Find why turbo4/turbo4 decodes about 30% slower than turbo4/q8_0 on the MI50. The full brief is on the share.
- `test_systemone_shared_prompt` fails on master too; fix or explain it.
- Finish or close PRs 12 and 14.

## Build and check
- Build and test on a real MI50 before merging: CI can't see speed or card faults.

## Don't
- Don't squash upstream syncs.
- Don't merge a fix before a live test.
- Don't put addresses, hostnames, logins, people's names or keys in this repo. Secrets live in environment files on the servers; docs name the variable only.
- Don't deploy, restart or change live settings without Wizard's OK. Tag the running image first so there is a way back.

## The rest of the notes
The full handoff (all systems, live paths, per-topic notes, project memory) is on the homelab NAS share: `HomeLab/handoff/START-HERE.md`. It isn't in this repo because it holds private details.
