---
name: commit-and-pr
description: Write Conventional Commit messages and author structured Pull Request descriptions. Use when committing changes, drafting commit messages, or creating and updating Pull Requests.
---

# Commit and Pull Request Skill

Use this skill whenever preparing commits or creating Pull Requests.

## 1. Review Staged Changes Before Committing

Follow the repository checks in `.agents/skills/dev-flow/SKILL.md` and commit only after they pass; never bypass verification checks.

1. Run `git status` and `git diff --staged` to confirm every staged hunk is intentional.
2. Verify no secrets, temporary files, or `.log/` outputs are staged.
3. Split unrelated work into separate, atomic commits.

## 2. Write Conventional Commit Messages

Follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:

```text
<type>(<optional-scope>): <concise imperative summary>

[optional body explaining WHY the change is needed]

[optional footer(s), e.g. Closes #123]
```

Allowed types:
- `feat`: New user-facing feature
- `fix`: Bug fix
- `refactor`: Code restructuring without changing external behavior
- `perf`: Performance improvement
- `docs`: Documentation-only changes
- `test`: Adding or updating tests
- `chore`: Tooling, dependencies, or maintenance tasks
- `ci`: CI/CD workflow changes
- `style`: Formatting or whitespace changes only

Guidelines:
- Keep the subject line under 72 characters, lowercase after the colon, and without a trailing period.
- Explain **why** in the body when the motivation is not obvious from the diff.

## 3. Create or Update a Pull Request

1. Use a PR title in Conventional Commit format (e.g., `feat(model): add cross-attention pooling option`).
2. Include these sections honestly:
   - **Summary**: What changed, why it was needed, and linked issues (`Closes #...`).
   - **Type of Change**: List the applicable change type (e.g., feature, fix, refactor, docs, test, chore).
   - **Testing**: Record the exact verification commands actually run (e.g., `uv run ruff check .`, `uv run deptry .`, relevant tests) and their outcomes.
   - **Checklist**: Confirm no `.log/` files, secrets, checkpoints, or unrelated edits are included, and that docstrings and docs stay in sync.
3. Target `main` unless the repository explicitly configures another default base branch.
