# Security policy

## Supported versions

Only the latest release of TxGuard is supported with security fixes.

## Reporting a vulnerability

Please **do not** open a public issue for a security problem.

Use GitHub's private vulnerability reporting:

1. Go to the repository Security tab.
2. Choose "Report a vulnerability".
3. Describe the issue, the impact, and a minimal reproduction if possible.

You should receive an acknowledgement within a few days. Do not include
secrets or private data in the report; use a minimal synthetic example.

## Scope

This library only snapshots and restores model state. It does not run
untrusted code, load remote models, or call remote services. Relevant issues
include unsafe deserialisation, permission problems in storage, or logic that
can make `reject()` silently fail to restore state.
