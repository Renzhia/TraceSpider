# Bundled research components

TraceSpider imports both runtimes under `m1_local`. Installation uses the source in this checkout. There is no runtime fetch or path injection.

| Component | Source snapshot | Included functionality |
| --- | --- | --- |
| [LongTraj](https://github.com/Jenna-Ma/LongTraj-Attribution/tree/9555dea123e2e1ec2631188511832bb8a7562093/longtraj) | [m1_local.longtraj](../src/m1_local/longtraj/) | Attribution engine, dependency tracing, LongRCA episode routing, prompts, model client and their runtime dependencies |
| [HarnessFix](https://github.com/HarnessFix/HarnessFix/tree/9167a0b9a58748c73b56c3ee04fdc3437ba0c56e/failure_analysis) | [m1_local.harnessfix](../src/m1_local/harnessfix/) | HTIR compilation, compact projection, trajectory summaries, prompt sanitization and repair operators |

The snapshots include local changes to LongTraj model request options, caching, localization evidence and episode handling, plus HarnessFix exception recognition. Package imports use relative paths. Standalone datasets, credentials, evaluation outputs, and external agent checkouts are excluded.

When upgrading, compare against the linked revisions, preserve the local changes, and run `python -m pytest tests/studio` without external research checkouts. The demo tests exercise both routing paths without making model calls.
