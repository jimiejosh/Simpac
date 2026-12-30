# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| 0.1.x | Yes |

## Reporting a Vulnerability

Please do **not** open public GitHub issues for security vulnerabilities.
Report security issues privately via GitHub Security Advisories
(`Security` tab -> `Report a vulnerability`) or contact the maintainers directly.

Please include:
- Affected component and version
- Impact assessment and minimal reproduction steps
- Any suggested remediation

We acknowledge reports within 48 hours and aim to release patches for Critical and High issues within 7 days.

## Safe Deployment Guidelines

- Always set a strong `SIMPAC_API_KEY` when running `simpac serve`, especially when binding beyond `127.0.0.1` or running behind a TLS reverse proxy.
- Keep raw HTTP `/sql` disabled unless strictly needed (when enabled, Simpac enforces read-only SQLite authorizer sandboxing and execution timeouts).
- Keep `.simpac` database files restricted to owner-only permissions (`0600`).
- Treat retrieved database records as untrusted reference data when using `ReplyMode.ENGLISH_LLM`.
