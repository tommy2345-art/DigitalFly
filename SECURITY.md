# Security policy

## Supported versions

Security reports are accepted for the current `main` branch and the latest tagged
release.

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting for the repository
(**Security → Report a vulnerability**). Do not open a public issue with exploit
details. This is a research simulation project without a hosted service or SLA;
reports are handled on a best-effort basis.

## Scope

DigitalFly is a local simulation, recording, and replay tool. It is not a network
service, a safety-critical controller, or a medical device. In-scope examples:

- a committed secret or credential;
- a path traversal or unsafe file handling issue in record/replay tooling;
- a dependency or supply-chain issue introduced by this repository.

Out of scope: the scientific validity of model outputs, GPU driver vulnerabilities,
and vulnerabilities in upstream projects that have their own reporting process
(`flybrain`, `flygym`, `mujoco`, `cupy`, GUI toolkits).

## Handling data and credentials

- Never commit API tokens, passwords, private keys, or personal access tokens.
- Treat recordings and logs as potentially sensitive: they can contain local paths,
  machine names, and environment details. Review them before publishing.
- The canonical demo assets are published through GitHub Releases. Other recordings
  may include local environment paths; sanitize them before sharing.
