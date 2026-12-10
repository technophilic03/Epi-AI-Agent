# Shared feature integration, 2026-12-10

Integrated the shared research features from master-aws bb961e024831729d56dbd23b27190db98604a9f4 onto native master a0c2d756bfd96d2ebc57ef00bc8458036ac22e3d.

The integration includes NHANES MCP discovery/extraction and explicit cycle clarification, dataset-plan and revision fixes, metadata/lineage handling, PubMed pacing/cache support without a required API key, local support feedback, optional conversation cost reporting, model compatibility fixes, and retained frontend assets. Native first-message recovery and accepted-review acknowledgements remain intact. The obsolete bundled local NHANES archive is removed; existing user study storage is not modified.

AWS infrastructure, deployment scripts, account policy/configuration, and deployment receipts are excluded. Native provider defaults and local Python execution remain. Benchmark exporters, dataset capture hooks, and expanded execution payloads are excluded; production provenance remains bounded.

Validation on the integration tree:

- Python regression suite: 824 passed, 2 skipped.
- Frontend suite: 324 passed.
- TypeScript/Vite production build and delivery manifest verification passed.
- Once-only real backend/browser support-feedback smoke passed, including SQLite persistence, replay, export, and mobile controls.
- Once-only real production separation smoke passed through Python execution, SQLite activity, LangGraph state, and API projection.
- Independent review completed; setup documentation now points to the included RePORT India Synthetic 0.4.0 archive. Separate 0.5.0 embedding guidance is explicitly conditional.

The frontend smoke used a temporary runtime and did not modify existing user conversations. Evidence is stored in the surrounding workspace outputs/2026-12-10-branch-sync directory.
