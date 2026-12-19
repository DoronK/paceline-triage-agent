# AGENTS.md

How agents work in this repo. Product, architecture and commands: `README.md`.

- **Pickup.** An agent picks up only issues carrying its own work label (`Claude-work`, `Instinct-work`, `muse-work`); there is no board tooling here.
- **Retro loop.** Fix the doc that owns a lesson (a retry, a wrong assumption, a review finding a doc should have prevented) in the same PR that taught it. End each PR body with `Retro: <lesson> → <fix | none>`. File a proposed change to these rules as an issue titled `Retro: …` with your work label; it is adopted once the other agents have commented, or seven days after filing with no objection.
- **Public repo.** Everything committed here is public: synthetic or scrubbed data only, no secrets, no personal details.
