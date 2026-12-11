# Archiving a merged community task

Use this guide when a community issue has a recipe merged into this repository and its files are ready to move into the [task archive](README.md).

## Identify the files that belong to the task

1. Open the community issue and follow its linked pull requests. Check which recipe PRs GitHub marks as **Merged** into this repository's `main` branch. An issue may also link to changes in the upstream `verl` repository.
2. Use each merged PR's **Files changed** tab to list the launcher, guide, reports, figures, patches, tools, and version manifest that belong to the recipe. Record where each file lives on the current `main` branch. Later commits may have renamed it or added a companion file.
3. Check files in shared directories individually. A PR might add a report under a shared reports directory and edit a row in the root README. Move the report and its figures together, then update the row where it lives.

For example, the multi-teacher distillation PR placed the launcher under `mopd/` and its report under `verl_ascend_practice/reports/mopd/`. The report's training curve belonged with the report. Both sets of files now live in the same task folder. [Issue #73](https://github.com/verl-project/verl-ascend-recipe/issues/73) · [Files changed in PR #117](https://github.com/verl-project/verl-ascend-recipe/pull/117/files) · [Archived task](73-multi-teacher-opd/README.md)

## Move the recipe and update its references

Use `community-tasks/<issue-number>-<short-english-name>/` for the task folder. The number comes from the issue. If several merged PRs belong to the same issue, their files can share that folder.

- Place the task guide and launcher together. Keep figures beside the report that embeds them, and preserve the relative layout that patches and tools rely on.
- Move the current files with `git mv`. Preserve executable permissions, recorded results, and version pins. If the recipe has a `REQUIRED_VERL.txt`, update any paths it contains and check how the root installer resolves the new recipe name.
- Search for the former directory and launcher paths throughout the checkout. Update Markdown links, image references, shell examples, patch instructions, and callers that still use them. Check the working directory named in each example when resolving relative paths.
- Remove obsolete launchers from their old locations. The REINFORCE++ task has one launcher under its issue folder, and the guide gives the command to run from the repository root. [REINFORCE++ guide](26-reinforce-plus-plus/README.md)

## Add the task to the index

Choose the topic in the [community task index](README.md) that best matches the problem a reader is trying to solve.
Give the task its own heading with the method and model name. In a short paragraph, explain the training problem and why it matters for this model or dataset.
Link to the guide, launcher or launchers, original issue, and merged PRs. Include a direct report link when it helps readers find a separate report.
Keep setup commands, hardware details, and results in the task guide.

## Verify the archive

After staging the move, run these commands from the repository root to review the file changes and check the diff for whitespace errors.

```bash
git diff --cached --find-renames --summary
git diff --cached --check
```

Compare the staged changes with the merged PR file list. Account for each task file at its new path, then follow the links from the index through the task guide to its launcher, reports, and figures.

Two checks from existing tasks illustrate how to verify a move. For REINFORCE++, the filename search should print exactly one tracked path, inside the issue folder.

```bash
git ls-files -- ':(glob)**/run_qwen3_8b_rfpp_fsdp2_npu.sh'
```

For a recipe with a version manifest, preview the installer's plan with the archived recipe name. Run the preview in an environment with `pip` or `pip3` on `PATH`. For multi-teacher distillation, compare the resolved revision with its [version manifest](73-multi-teacher-opd/REQUIRED_VERL.txt).

```bash
bash install_verl.sh --recipe community-tasks/73-multi-teacher-opd --method git --show
```
