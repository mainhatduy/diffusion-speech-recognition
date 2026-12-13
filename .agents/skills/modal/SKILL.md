---
name: modal
description: >-
  Run, deploy, or debug workloads on the Modal cloud platform. Use for the Modal
  CLI and SDK, GPU training and inference, batch jobs, App logs, Volumes,
  Secrets, and Sandboxes on Modal.
metadata:
  version: "1.6.4"
---

# Modal

Modal runs Python functions and GPU workloads in the cloud. Running jobs,
deploying Apps, and querying workspace resources require network access and
Modal authentication.

## Choose the CLI

Use the project's configured Modal SDK if it has one. For example, use
`uv run modal` in a uv project that declares the SDK.
`diffusion-speech-recognition` does not declare `modal` in `pyproject.toml` by
default. For CLI-only tasks, use an existing `modal` executable or run
`uvx --from 'modal==1.6.4' modal` without changing the project dependencies. If
a job entrypoint imports project dependencies, run it in an environment that has
both `diffusion-speech-recognition` and Modal installed.

Run `modal --version` and `modal <command> --help` before relying on options
from an example. Commands below use `modal` as shorthand for the selected
invocation. Run job commands without a TTY so logs stay readable, and follow
the [repository logging rule](../../rules/terminal-logging.md).

## Run and observe jobs

- Use `modal run path/to/job.py` for an ephemeral run. For GPU jobs, see the
  [training quickstart](references/guide/training-quickstart.md) and
  [GPU options](references/guide/gpu.md).
- Use `modal deploy path/to/job.py` when the user requests a persistent App.
  See [managing deployments](references/guide/managing-deployments.md) for
  deployment and rollback behavior.
- Use `modal app list` and `modal app logs <app>` to identify and observe
  Apps in the intended profile and environment. See
  [programmatic observability](references/guide/programmatic-observability.md)
  when App-level logs are insufficient.
- Refer to the [Volumes guide](references/guide/volumes.md) for datasets and
  checkpoints, the [Secrets guide](references/guide/secrets.md) for credentials,
  and the [Sandboxes guide](references/guide/sandboxes.md) for isolated
  execution.
- For workspace spend or remaining credit estimates, use
  [check-modal-credits](../check-modal-credits/SKILL.md).

## Match documentation to the SDK

The bundled [API reference](references/api/intro.md), [guides](references/guide/index.md),
and [examples](references/examples/index.md) came with the Modal 1.6.4 skill.
Use the installed CLI help and the [official documentation index](https://modal.com/llms.txt)
for newer releases. If the task calls for refreshing the bundled skill,
review `modal skills update --help` and run the update on a working branch.

For async Python calls, use Modal's documented `.aio()` methods, such as
`await function.remote.aio(...)`. Use the
[JavaScript SDK](https://modal.com/docs/sdk/js/latest/intro) or
[Go SDK](https://modal.com/docs/sdk/go/latest/intro) documentation when working
in those languages.
