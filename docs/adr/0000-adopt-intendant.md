# ADR-0000: Adopt intendant

- **Status**: accepted
- **Date**: 2026-12-24
- **Stacks**: * (cross-cutting)

## Context

This repository is an iso-upstream fork: the MLX port lives in files next to the upstream
ones, which stay unmodified apart from the few exceptions listed in `AGENTS.md`. It still needs the repository standards used by
the sibling MLX ports: CI, commit messages, secret scan, changelog, decision records.

[intendant](https://github.com/dgrauet/intendant) describes these standards as rules and
audits a repository against them.

## Decision

- Adopt intendant, configured by `.intendant.toml` at the root.
- Use `stack = "auto"`. The repository has no `pyproject.toml`, and the `python` stack adds
  packaging rules that the fork cannot meet without changing the upstream layout.
- Use `enforcement = "advisory"`: findings are reported and block nothing.
- Exempt a rule only when it conflicts with the iso-upstream nature of the fork, with the
  reason written in `.intendant.toml`. Any other gap stays visible in the audit until fixed.
- Record later architecture decisions in `docs/adr/`, numbered from 0001.

## Consequences

- `intendant audit .` lists the gaps between the repository and the standards.
- Tools that rewrite files must be limited to the files of the port. The whitespace hooks of
  `.pre-commit-config.yaml` use an allowlist, which has to be extended when the port adds a
  file outside the listed patterns.

## Alternatives considered

- Keep the conventions implicit. Rejected: gaps with the sibling repositories go unnoticed.
- Apply every rule without exemptions. Rejected: some rules, such as automated dependency
  bumps, would modify upstream files and make merges from upstream conflict.

## Exit

Remove `.intendant.toml`. Nothing at run time or in CI depends on intendant.
