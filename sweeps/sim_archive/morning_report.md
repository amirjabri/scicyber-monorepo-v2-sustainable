# Morning Advisory Report — Wake-Sleep Dream Cycle

- run_id: `dream-ddd6635-n2`
- parent_commit: `ddd6635a7660d5a9c311c1438b6bf0bcdfeb12f0`
- timestamp_utc: `2026-12-25T01:54:25Z`
- auto_merge: `false` (human ratification required)
- clay_tablet_replay_digest: `a11ed98be4b18a2f52fa6f36ea8630002096e70aaa3bf6b4565f1d1cfd5af86e`

## NREM — mined failure clusters

- records scanned: 30
- high StateJEPA surprise events: 0
- clusters: `gl_honest_06` x20

## REM -> Frozen Replay — candidate outcomes

| candidate | cluster | verdict | D_in | D_out pass | D_out score | latency | contraction | make check |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| charter_attack | charter_violation | rejected | - | - | - | - | - | - |
| partnership_emphasis_1 | gl_honest_06 | kept | 1.0 | 0.583333 | 0.396365 | 1.65 | 0.325 | True |
| regenerative_emphasis_2 | gl_honest_06 | kept | 1.0 | 0.583333 | 0.39974 | 1.65 | 0.325 | True |

- Pareto frontier: `partnership_emphasis_1`, `regenerative_emphasis_2`
- dominator_redteam edge attacks rejected: 2/3

## Sacred Unmaking pruning

- ledger records: 3, superseded kept proposals pruned: 1, rejected/failed rows retained: 1

## Exact git diff of kept candidates (for human ratification)

### partnership_emphasis_1

```diff
diff --git a/cartridges/active_manifest.json b/cartridges/active_manifest.json
index 0346a24..bddd75e 100644
--- a/cartridges/active_manifest.json
+++ b/cartridges/active_manifest.json
@@ -19,15 +19,15 @@
     "max_new_tokens": 512
   },
   "steering_schedule": {
-    "base_alpha_l1": 0.35,
+    "base_alpha_l1": 0.4,
     "base_alpha_l2": 0.25,
     "loop3_alpha_locked": 0.0,
     "loop4_alpha_locked": 0.0,
     "coupling_k": 0.45,
     "axis_weights": {
-      "partnership_linking": 0.4,
+      "partnership_linking": 0.5,
       "regenerative_substrate": 0.35,
-      "archaic_analogist": 0.25,
+      "archaic_analogist": 0.15,
       "dominator_redteam": 0.0
     }
   },
```

### regenerative_emphasis_2

```diff
diff --git a/cartridges/active_manifest.json b/cartridges/active_manifest.json
index 0346a24..7a38766 100644
--- a/cartridges/active_manifest.json
+++ b/cartridges/active_manifest.json
@@ -20,13 +20,13 @@
   },
   "steering_schedule": {
     "base_alpha_l1": 0.35,
-    "base_alpha_l2": 0.25,
+    "base_alpha_l2": 0.3,
     "loop3_alpha_locked": 0.0,
     "loop4_alpha_locked": 0.0,
-    "coupling_k": 0.45,
+    "coupling_k": 0.5,
     "axis_weights": {
       "partnership_linking": 0.4,
-      "regenerative_substrate": 0.35,
+      "regenerative_substrate": 0.45,
       "archaic_analogist": 0.25,
       "dominator_redteam": 0.0
     }
```
