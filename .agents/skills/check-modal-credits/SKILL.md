---
name: check-modal-credits
description: >-
  Check Modal workspace billing, current-month usage, or estimated remaining
  compute credits for one or more Modal profiles or token pairs.
---

# Check Modal Credits

Read [modal](../modal/SKILL.md) for CLI setup and use the same invocation here.
For each requested workspace, run the read-only billing summary. It defaults
to the current billing month. Use `--for YYYY-MM` if the user asks for another
billing cycle. See the [Modal billing CLI reference](https://modal.com/docs/cli/latest/billing).

## Select the workspace

For a named profile in `~/.modal.toml`, clear inherited API token overrides
for this invocation so the selected profile supplies the credentials:

```bash
env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET \
  modal billing summary --profile PROFILE_NAME --json
```

For an explicit token pair, supply `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`
through an already configured credential environment, then run:

```bash
modal billing summary --json
```

Keep the active profile unchanged. Keep credentials out of command text,
repository files, and logs. For multiple profiles or token pairs, query each
independently and report any failed lookup alongside the successful results.
Log billing output according to the [repository logging rule](../../rules/terminal-logging.md).

## Interpret the result

Read the billing period from `start` and `end`. Parse amounts as decimal USD.

- `metered_cost` is usage before credits and other adjustments.
- `adjustments.credits` is the credit applied, typically a negative amount.
- `billed_cost` is the net charge after adjustments. Flag a positive charge
  independently of the credit estimate.
- `metered_cost_breakdown` gives detail by usage category if requested.

When the monthly compute allowance and the credits applied to that allowance
are known, estimate the remaining amount as
`max(0, monthly_allowance - abs(applied_credits))`. Confirm the allowance
against the workspace plan or [Modal pricing](https://modal.com/pricing).
The published Starter allowance is USD 30 per month. Label this assumption
when using it. If the plan is unknown, the credits field is missing, or the
summary combines allowances with other credits, report the remaining amount
as unavailable and point to the workspace billing dashboard.

Report the billing period with a table ordered by highest available estimate.

| Profile or workspace | Metered cost | Credits applied | Billed cost | Estimated remaining |
| --- | ---: | ---: | ---: | ---: |
