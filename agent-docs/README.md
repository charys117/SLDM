# Agent Docs

This directory is for agent-authored working notes that should be kept in the
repository and read by future agents.

Start with:

- `current-state.md`: current branch, remote, thesis branch, DDPM baseline, and
  documentation status notes.
- `cifar10-heavy-tail-subset.md`: local probe for class-balanced heavy-tail and
  low-tail subsets inside CIFAR-10.

Use this for:

- task handoffs
- investigation notes
- implementation plans that should persist
- summaries of local experiments or repo maintenance work
- branch cleanup records
- repo-state snapshots

Do not use this for:

- secrets or credentials
- large generated artifacts
- raw training logs or checkpoints
- final experiment reports that belong under `reports/`

The ignored `.agents/` directory is for local agent scratch/context files. Put
notes here only when they should be visible to future repo users.
