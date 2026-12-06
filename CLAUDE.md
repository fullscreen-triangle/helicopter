# helicopter — toolbelt notes for this repo

The global toolbelt (`~/.claude/CLAUDE.md`) applies. These are the measurements that
are specific to this tree (taken 2026-10-28); re-check them if the layout changes.

## Shape of the tree

- 20,881 indexed symbols, **75% prose** (9,189 `section` + 6,411 `heading`). Most
  of the repo is papers (`.tex`) and guides, not code.
- **Root layout (since 2026-12-06):** only `docs/`, `public/`, `python/`, `rust/`,
  `typescript/`. Each project moved as a unit into the folder of its code language;
  papers and guides went to `docs/`. Paths inside `.tex` files were not updated.
  The measurements below predate the move; re-index (`purpose index`,
  `spraypaint index`) before trusting any path they print.
- **`python/maxwell/` and `python/pixel_maxwell_demon/` are near-copies** (~4.5k symbols each,
  137 differing files). Every `purpose ask` hit in them comes back twice, and
  `tracker repo_sense` spends its salient slots on both copies. Discount the
  duplicate; prefer `maxwell/` when they agree.
- Core code: `python/helicopter/` (Python package), `rust/src/` (Rust, `rust/Cargo.toml`),
  `python/turbine/`, `python/maxwell/src/`. Web: `typescript/hieronymus/` (Next.js, on
  Vercel), `typescript/hammerhead/`, `typescript/scope-lang/`.
- `docs/` is the GitHub Pages (Jekyll) site; folders moved into it are listed in
  `docs/_config.yml` `exclude` so they are not published.
- Tracked in the tracker federation as `helicopter`.

## Which tool, here

| Question | Use | Notes |
|---|---|---|
| Where is `X` defined? | `purpose ask "X"` | 0.13s. Index has no vendored noise. |
| Which passage argues this? | `tracker repo_search` with `scenes` | Not bare `spraypaint` — see secrets below. |
| What breaks if I touch this file? | `purpose ckg why <path>` | Lens is tuned (`.purpose/lens.toml`); agreed with Grep on a spot check. |
| Is this README/paper still true? | `martial check FILE --profile software-doc\|manuscript` | |

Pass real scenes to `repo_search`: since the reorganisation the top-level dirs are
`["python","rust","typescript","docs"]`. Whether a nested scene such as
`python/helicopter` works (so that `python/pixel_maxwell_demon` can be left out) is untested.

## Secrets in the tree

`.claude/settings.local.json` holds a live gateway credential. It is gitignored (by
`*.json`), but spraypaint does not read `.gitignore`, so a committed bare
`spraypaint ask` could print it. Use `tracker repo_search`, which withholds `.claude/`
and `*.local.json`.

## What did not help here

- **`wt static helicopter`** (1,078 units): Aperture-dominated, but every zone has the
  same R_est (0.3679) and is just one file's helper functions. 5,747 calls dropped as
  external (numpy/torch). Not informative; don't rerun expecting a map.
- **`martial` on `README.md`**: real problems are the missing `helicopter.gif` and
  `cargo run --bin categorical_demo` (no such binary). `LICENSE` and `PV` flagged as
  undefined acronyms are false positives.
- Not applicable: `smith`, `ndombolo` (no `.ndo` files), `lattice`, `srn-fleet`.
