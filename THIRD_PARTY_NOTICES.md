# Third-party notices

This artifact does not redistribute third-party source code. For each upstream
project it ships only the pinned commit and a patch (`*/patches/*.patch`) that
records our changes. Apply a patch to your own checkout of the upstream project;
the patched result stays under the upstream project's own terms.

| Upstream | Pinned commit | Upstream license (as of Dec 2026) | What we ship |
|---|---|---|---|
| uiuctml/MergeBench | dedf1b1 | No license file in the repository | `standard_track/patches/mergebench_merging.patch` (changes to `merging/` and `scripts/merge.sh`); fetch with `standard_track/fetch_mergebench.sh` |
| MqLeet/LED-Merging | 1149224 | No license stated | `*/patches/led_merging.patch` |
| aladinD/SafeMERGE | 2af08c1 (real-world track), 6724444 (checked for the standard track) | No license stated | commit hash and run instructions only |
| hammoudhasan/MergeAlign (LM-Cocktail 0.0.4) | 4d959be | CC BY-NC-SA 4.0 | `*/patches/lm_cocktail_fp32.patch` (a derivative of CC BY-NC-SA 4.0 material: non-commercial, share-alike) |
| nouhadziri/safety-eval-fork | 2920bb85 | Apache-2.0 | `standard_track/patches/safety_eval_fork.patch` |
| EleutherAI/lm-evaluation-harness | d6de8164 | MIT | used as a dependency; not modified in this artifact except via the answer extractor in `standard_track/safemerge/` |
| bigcode-project/bigcode-evaluation-harness | 8fc5bae6 | Apache-2.0 | used as a dependency |
| arcee-ai/mergekit | 0.1.5 (PyPI) | LGPL-3.0-only | used as an unmodified dependency |

Benchmarks, judge models and model checkpoints are obtained from their original
sources under their own terms and are not included here.

For the upstream projects that state no license, we have contacted / will contact
the authors about redistribution of the patches before the camera-ready release.
