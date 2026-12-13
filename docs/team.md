# Team and ownership

| Folder | Owner | Delivery |
| --- | --- | --- |
| `variants/`, `train/`, `notebooks/`, `scripts/` | Amrik | Policy bring-up, variant checks, training and portable runners |
| `data/`, `eval/`, `results/` | Aaditya | Dataset and prompt tools, evaluation and report artifacts |
| `harness/` | Yuvan | RPent adapter, fixed-plan replay and live-planner evaluation |
| `policies/`, `sweeps/` | Amrik | Coordinate contract changes with Yuvan and evaluation settings with Aaditya |
| `docs/` | Amrik | Coordinate protocol changes with Aaditya before merging |

Create the `data/`, `train/`, and `variants/` directories as their first implementations land. The current [training and variant commands](sweeps.md) run from `scripts/`.

Open a branch and PR for changes. Include the command and the result of a smoke check for changed runners. For cross-folder changes, request review from the affected owners.

## Dec 14–16 milestones

| Due | Milestone | Outcome |
| --- | --- | --- |
| Dec 14, 2026 | Agree on the protocol and API | Verify one Colab episode and agree on observation and action conventions |
| Dec 15, 2026 | Run paired evaluation | Finish the stock versus half-step Object runs and check the RPent adapter with a fixed plan when available |
| Dec 16, 2026 | Freeze report and demo inputs | Review the result CSVs, pick the demo checkpoint, and save the run command and replay |

Use **To do**, **In progress**, and **Done** as board columns. Link PRs to the milestone they address. The repo owner can add teammates under Settings → Collaborators. Once they have write access, add their handles to [.github/CODEOWNERS](../.github/CODEOWNERS).
