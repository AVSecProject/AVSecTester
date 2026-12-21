# Skills

Vetted, repo-specific procedures for AI agents working on AVSecTester. Prefer a skill here over
improvising; each one encodes the project's own rules and known failure modes. Read the skill's
`SKILL.md` before running its steps.

| Skill | Use it to |
|---|---|
| [run-ci-checks](run-ci-checks/SKILL.md) | Run the deterministic CI gate locally before a push or PR |
| [select-segments](select-segments/SKILL.md) | Generate a committed segment file from a selection config |
| [add-avstack](add-avstack/SKILL.md) | Add a built-in driving system under `avstacks/implemented/` |
| [add-attack](add-attack/SKILL.md) | Add a built-in attack under `attacks/implemented/` |
| [add-metric](add-metric/SKILL.md) | Add an evaluation metric in the right place |
| [quick-run](quick-run/SKILL.md) | Run a trimmed config to verify the pipeline before a full GPU run |

A skill's `SKILL.md` is the source of truth for its procedure. When a procedure changes, update the
skill in the same change.
