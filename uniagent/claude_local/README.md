# Claude installation in private sandboxes

## Introduction

When a sandbox cannot reach the public Claude installer, `claude-install.patch` lets Uni-Agent download an executable from `CLAUDE_BINARY_URL`. If the download fails or no URL is set, Uni-Agent uses its native installation flow.

## Usage

Both platform recipes apply the patch automatically. Set this in the recipe's private configuration:

```bash
CLAUDE_BINARY_URL=http://assets.example.com/claude
```

The URL must be reachable from the sandbox and serve a binary matching its architecture. Guests need `curl` or `wget` and write access to `/usr/local/bin`.

For standalone use, apply the patch to Uni-Agent commit `04d38d47b9085709c2e3700bd913020d601a82bc`:

```bash
git -C /path/to/uni-agent apply /path/to/uniagent/claude_local/claude-install.patch
```
