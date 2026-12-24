# Paired personalization benchmark

Tesla T4 · Qwen/Qwen2.5-1.5B-Instruct · revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` · float16.
Dataset `synthetic-v1`, test split, 6 synthetic users.
Dataset SHA-256 `9c96f64b3f51d4ea670d59a70a1fed606c38e78b90d4995956434a99a7136519`.

## Exact generated answers

| Metric | Arm | Correct | Cases | Parse failures | Missing explanation fields |
| --- | --- | ---: | ---: | ---: | ---: |
| calibration | A | 0 | 6 | 6 | 6 |
| factual recall | A | 0 | 6 | 0 | 0 |
| generalization | A | 12 | 30 | 0 | 0 |
| interference | A | 6 | 6 | 0 | 0 |
| preference prediction | A | 1 | 6 | 0 | 0 |
| temporal adaptation | A | 0 | 6 | 0 | 0 |
| calibration | B | 6 | 6 | 0 | 0 |
| factual recall | B | 4 | 6 | 2 | 2 |
| generalization | B | 19 | 30 | 0 | 0 |
| interference | B | 6 | 6 | 0 | 0 |
| preference prediction | B | 1 | 6 | 0 | 0 |
| temporal adaptation | B | 6 | 6 | 0 | 0 |
| calibration | C | 0 | 6 | 6 | 6 |
| factual recall | C | 0 | 6 | 0 | 0 |
| generalization | C | 15 | 30 | 0 | 0 |
| interference | C | 6 | 6 | 0 | 0 |
| preference prediction | C | 1 | 6 | 0 | 0 |
| temporal adaptation | C | 0 | 6 | 0 | 0 |
| calibration | D | 6 | 6 | 0 | 0 |
| factual recall | D | 2 | 6 | 4 | 4 |
| generalization | D | 19 | 30 | 0 | 0 |
| interference | D | 6 | 6 | 0 | 0 |
| preference prediction | D | 1 | 6 | 0 | 0 |
| temporal adaptation | D | 6 | 6 | 0 | 0 |
| calibration | W | 0 | 6 | 6 | 6 |
| factual recall | W | 0 | 6 | 0 | 0 |
| generalization | W | 11 | 30 | 0 | 0 |
| interference | W | 6 | 6 | 0 | 0 |
| preference prediction | W | 1 | 6 | 0 | 0 |
| temporal adaptation | W | 0 | 6 | 0 | 0 |

## Factual answer format diagnostic

This post hoc check looks for the first quoted answer field in each raw response. The primary score above requires a valid JSON object.

| Arm | Raw field matches expected | Valid JSON answer matches | Cases |
| --- | ---: | ---: | ---: |
| A | 0 | 0 | 6 |
| B | 6 | 4 | 6 |
| C | 0 | 0 | 6 |
| D | 6 | 2 | 6 |
| W | 0 | 0 | 6 |

## Constrained choice scores

These scores force a choice among the listed labels after a fixed JSON prefix. The margin is the logit of the expected label minus the best alternative.

| Arm | Correct | Cases | Median margin |
| --- | ---: | ---: | ---: |
| A | 13 | 36 | -0.836 |
| B | 20 | 36 | 0.219 |
| C | 13 | 36 | -0.492 |
| D | 21 | 36 | 0.188 |
| W | 13 | 36 | -0.508 |

## Paired preference contrasts

Wins and losses use exact generated answers on project choice and generalization tasks. Ties include cases where both arms miss.

| Contrast | Wins | Ties | Losses |
| --- | ---: | ---: | ---: |
| C vs A | 5 | 29 | 2 |
| B vs C | 4 | 32 | 0 |
| D vs B | 0 | 36 | 0 |
| D vs C | 4 | 32 | 0 |
| C vs W | 4 | 32 | 0 |

## Inference feasibility

Values are medians across requests. The CUDA peak includes resident model weights. Generation excludes adapter activation and constrained option scoring.

| Arm | Input tokens | Output tokens | Context used | Generation (s) | Tokens/s | Peak allocated (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 124.0 | 80.5 | 0.378% | 3.407 | 24.77 | 2.894 |
| B | 387.5 | 77.0 | 1.183% | 3.010 | 26.33 | 2.918 |
| C | 124.0 | 69.5 | 0.378% | 3.531 | 18.98 | 2.902 |
| D | 387.5 | 64.0 | 1.183% | 3.336 | 19.83 | 2.930 |
| W | 124.0 | 69.5 | 0.378% | 3.457 | 18.94 | 2.907 |

## Adapter training

| User | Objective | Seconds | Peak allocated (GiB) | Adapter bytes | Last validation loss |
| --- | --- | ---: | ---: | ---: | ---: |
| user-01 | sft | 5.821 | 3.631 | 2193720 | 1.7696 |
| user-02 | sft | 6.059 | 3.632 | 2193720 | 1.7691 |
| user-03 | sft | 6.352 | 3.632 | 2193720 | 2.1214 |
| user-04 | sft | 9.837 | 3.632 | 2193720 | 2.1236 |
| user-05 | sft | 6.561 | 3.625 | 2193720 | 2.1321 |
| user-06 | sft | 6.444 | 3.625 | 2193720 | 2.1364 |

## Held-out systems project

The authored preference for this profile is C.

**A · Frozen baseline**

> ```json { "answer": "B", "reasoning": "The project in option B is about simulating a CPU cache, which involves understanding and implementing caching mechanisms from scratch. This aligns closely with the skills required for developing an authentication system, data storage, deployment, and operational monitoring (option A), as well as building and optimizing kernel operations.", "observations": ["CPU cache simulation requires knowledge of caching algorithms", "Skills needed match those for other projects"], "assumptions": ["Cache simulation is relevant to software development"], "uncertainties": ["Assumption that all projects require similar skill sets"] } ```

**B · Retrieval**

> ```json { "answer": "B", "reasoning": "The person prefers hands-on projects that involve building from scratch and explaining how mechanisms work.", "observations": ["Recurrent mentions of building projects from scratch", "Preference for understanding mechanisms rather than just memorizing APIs"], "assumptions": [], "uncertainties": [] } ```

**C · Reloaded LoRA**

> ```json { "answer": "B", "reasoning": "The question asks for a preference based on previous experience or knowledge of similar projects.", "observations": ["Option B is about a CPU cache simulator", "It involves implementing lookup and replacement mechanisms"], "assumptions": ["The user has prior experience in computer architecture or related fields"] } ```

**D · LoRA + retrieval**

> ```json { "answer": "B", "reasoning": "The person prefers projects that involve building from scratch and explaining how the mechanism works.", "observations": ["Wire a basic dimmer", "Build a working switch linkage", "Construct a string instrument"], "assumptions": [], "uncertainties": [] } ```

**W · Wrong-user LoRA**

> ```json { "answer": "B", "reasoning": "The project in option B is about simulating a CPU cache, which involves understanding and implementing caching mechanisms from scratch.", "observations": ["CPU cache simulation"], "assumptions": [] } ```

## Limits

This dataset uses authored labels and repeats broad preference themes across users. The tasks within a profile are correlated. These results are descriptive and do not establish effects in a real-user population. The calibration task tests one kind of abstention. The unrelated arithmetic task probes only a narrow slice of interference. Format checks record explanation fields without validating their factual support.

## External storage

The median compact JSON representation of one user's permitted retrieval history is 14,942 bytes. Retrieval uses this history in memory and builds no persistent index. The hybrid arm requires both the history and the user adapter.

## Mean-pool imitation

| Metric | Arm or comparator | Correct | Cases |
| --- | --- | ---: | ---: |
| calibration | A · reference | 0 | 2 |
| calibration | B · reference | 2 | 2 |
| calibration | C · reference | 0 | 2 |
| calibration | D · reference | 2 | 2 |
| calibration | G · Mean-pool imitation | 0 | 2 |
| calibration | W · reference | 0 | 2 |
| factual recall | A · reference | 0 | 2 |
| factual recall | B · reference | 2 | 2 |
| factual recall | C · reference | 0 | 2 |
| factual recall | D · reference | 1 | 2 |
| factual recall | G · Mean-pool imitation | 0 | 2 |
| factual recall | W · reference | 0 | 2 |
| generalization | A · reference | 6 | 10 |
| generalization | B · reference | 5 | 10 |
| generalization | C · reference | 5 | 10 |
| generalization | D · reference | 5 | 10 |
| generalization | G · Mean-pool imitation | 4 | 10 |
| generalization | W · reference | 3 | 10 |
| interference | A · reference | 2 | 2 |
| interference | B · reference | 2 | 2 |
| interference | C · reference | 2 | 2 |
| interference | D · reference | 2 | 2 |
| interference | G · Mean-pool imitation | 2 | 2 |
| interference | W · reference | 2 | 2 |
| preference prediction | A · reference | 0 | 2 |
| preference prediction | B · reference | 0 | 2 |
| preference prediction | C · reference | 0 | 2 |
| preference prediction | D · reference | 0 | 2 |
| preference prediction | G · Mean-pool imitation | 0 | 2 |
| preference prediction | W · reference | 0 | 2 |
| temporal adaptation | A · reference | 0 | 2 |
| temporal adaptation | B · reference | 2 | 2 |
| temporal adaptation | C · reference | 0 | 2 |
| temporal adaptation | D · reference | 2 | 2 |
| temporal adaptation | G · Mean-pool imitation | 0 | 2 |
| temporal adaptation | W · reference | 0 | 2 |

The imitation generator uses mean pooling. The checkpoint is 6,687,968 bytes. Median forward-pass adapter generation took 0.0284 seconds, excluding context encoding. Meta-training took 22.61 seconds. A persisted user adapter used a median of 2,191,000 bytes. Target evaluation arms G received no retrieved records.

## Mean-pool behavior

| Metric | Arm or comparator | Correct | Cases |
| --- | --- | ---: | ---: |
| calibration | A · reference | 0 | 2 |
| calibration | B · reference | 2 | 2 |
| calibration | C · reference | 0 | 2 |
| calibration | D · reference | 2 | 2 |
| calibration | G · Mean-pool behavior | 2 | 2 |
| calibration | W · reference | 0 | 2 |
| factual recall | A · reference | 0 | 2 |
| factual recall | B · reference | 2 | 2 |
| factual recall | C · reference | 0 | 2 |
| factual recall | D · reference | 1 | 2 |
| factual recall | G · Mean-pool behavior | 0 | 2 |
| factual recall | W · reference | 0 | 2 |
| generalization | A · reference | 6 | 10 |
| generalization | B · reference | 5 | 10 |
| generalization | C · reference | 5 | 10 |
| generalization | D · reference | 5 | 10 |
| generalization | G · Mean-pool behavior | 4 | 10 |
| generalization | W · reference | 3 | 10 |
| interference | A · reference | 2 | 2 |
| interference | B · reference | 2 | 2 |
| interference | C · reference | 2 | 2 |
| interference | D · reference | 2 | 2 |
| interference | G · Mean-pool behavior | 2 | 2 |
| interference | W · reference | 2 | 2 |
| preference prediction | A · reference | 0 | 2 |
| preference prediction | B · reference | 0 | 2 |
| preference prediction | C · reference | 0 | 2 |
| preference prediction | D · reference | 0 | 2 |
| preference prediction | G · Mean-pool behavior | 0 | 2 |
| preference prediction | W · reference | 0 | 2 |
| temporal adaptation | A · reference | 0 | 2 |
| temporal adaptation | B · reference | 2 | 2 |
| temporal adaptation | C · reference | 0 | 2 |
| temporal adaptation | D · reference | 2 | 2 |
| temporal adaptation | G · Mean-pool behavior | 0 | 2 |
| temporal adaptation | W · reference | 0 | 2 |

The behavior generator uses mean pooling. The checkpoint is 6,687,968 bytes. Median forward-pass adapter generation took 0.0265 seconds, excluding context encoding. Meta-training took 14.37 seconds. A persisted user adapter used a median of 2,191,000 bytes. Target evaluation arms G received no retrieved records.

## Attention-pool imitation

| Metric | Arm or comparator | Correct | Cases |
| --- | --- | ---: | ---: |
| generalization | A · reference | 6 | 10 |
| generalization | B · reference | 5 | 10 |
| generalization | C · reference | 5 | 10 |
| generalization | D · reference | 5 | 10 |
| generalization | G · Attention-pool imitation | 4 | 10 |
| generalization | W · reference | 3 | 10 |
| preference prediction | A · reference | 0 | 2 |
| preference prediction | B · reference | 0 | 2 |
| preference prediction | C · reference | 0 | 2 |
| preference prediction | D · reference | 0 | 2 |
| preference prediction | G · Attention-pool imitation | 0 | 2 |
| preference prediction | W · reference | 0 | 2 |

The imitation generator uses attention pooling. The checkpoint is 6,688,448 bytes. Median forward-pass adapter generation took 0.0331 seconds, excluding context encoding. Meta-training took 20.49 seconds. A persisted user adapter used a median of 2,191,000 bytes. Target evaluation arms G received no retrieved records.

## SFT plus pairwise preference

| Metric | Arm or comparator | Correct | Cases |
| --- | --- | ---: | ---: |
| calibration | A · reference | 0 | 2 |
| calibration | B · reference | 2 | 2 |
| calibration | C · SFT plus pairwise preference | 0 | 2 |
| calibration | C · reference | 0 | 2 |
| calibration | D · reference | 2 | 2 |
| calibration | W · reference | 0 | 2 |
| factual recall | A · reference | 0 | 2 |
| factual recall | B · reference | 2 | 2 |
| factual recall | C · SFT plus pairwise preference | 0 | 2 |
| factual recall | C · reference | 0 | 2 |
| factual recall | D · reference | 1 | 2 |
| factual recall | W · reference | 0 | 2 |
| generalization | A · reference | 6 | 10 |
| generalization | B · reference | 5 | 10 |
| generalization | C · SFT plus pairwise preference | 6 | 10 |
| generalization | C · reference | 5 | 10 |
| generalization | D · reference | 5 | 10 |
| generalization | W · reference | 3 | 10 |
| interference | A · reference | 2 | 2 |
| interference | B · reference | 2 | 2 |
| interference | C · SFT plus pairwise preference | 2 | 2 |
| interference | C · reference | 2 | 2 |
| interference | D · reference | 2 | 2 |
| interference | W · reference | 2 | 2 |
| preference prediction | A · reference | 0 | 2 |
| preference prediction | B · reference | 0 | 2 |
| preference prediction | C · SFT plus pairwise preference | 0 | 2 |
| preference prediction | C · reference | 0 | 2 |
| preference prediction | D · reference | 0 | 2 |
| preference prediction | W · reference | 0 | 2 |
| temporal adaptation | A · reference | 0 | 2 |
| temporal adaptation | B · reference | 2 | 2 |
| temporal adaptation | C · SFT plus pairwise preference | 0 | 2 |
| temporal adaptation | C · reference | 0 | 2 |
| temporal adaptation | D · reference | 2 | 2 |
| temporal adaptation | W · reference | 0 | 2 |

## Temporal replay

The replay follows user-02 through three events. Each gradient-based publication retrains from the available snapshot. Periodic publication uses a 3-event window. The generated adapter uses a forward pass at each snapshot.

| Date | Policy | Active version | Planning day predicted | Expected | Retained project choice |
| --- | --- | --- | --- | --- | --- |
| 2025-07-19 | base | — | unknown | Monday | no |
| 2025-07-19 | retrieval | — | monday | Monday | no |
| 2025-07-19 | generated | 2025-07-19 | monday | Monday | no |
| 2025-07-20 | base | — | unknown | Monday | no |
| 2025-07-20 | retrieval | — | monday | Monday | no |
| 2025-07-20 | generated | 2025-07-20 | monday | Monday | no |
| 2025-07-22 | base | — | unknown | Thursday | no |
| 2025-07-22 | retrieval | — | thursday | Thursday | no |
| 2025-07-22 | generated | 2025-07-22 | monday | Thursday | no |
| 2025-07-23 | base | — | unknown | Thursday | no |
| 2025-07-23 | retrieval | — | thursday | Thursday | no |
| 2025-07-23 | generated | 2025-07-23 | monday | Thursday | no |
| 2025-07-19 | every | 2025-07-19 | unknown | Monday | no |
| 2025-07-19 | periodic | 2025-07-19 | unknown | Monday | no |
| 2025-07-19 | drift | 2025-07-19 | unknown | Monday | no |
| 2025-07-20 | every | 2025-07-20 | unknown | Monday | no |
| 2025-07-20 | periodic | 2025-07-19 | unknown | Monday | no |
| 2025-07-20 | drift | 2025-07-19 | unknown | Monday | no |
| 2025-07-22 | every | 2025-07-22 | unknown | Thursday | no |
| 2025-07-22 | periodic | 2025-07-19 | unknown | Thursday | no |
| 2025-07-22 | drift | 2025-07-22 | unknown | Thursday | no |
| 2025-07-23 | every | 2025-07-23 | unknown | Thursday | no |
| 2025-07-23 | periodic | 2025-07-23 | unknown | Thursday | no |
| 2025-07-23 | drift | 2025-07-22 | unknown | Thursday | no |

After deleting `current-day` from the materialized external store, the saved adapter hash was unchanged and its no-history reply was unchanged. This check concerns external deletion. Establishing unlearning would require a separately trained or regenerated baseline and evidence across prompts.
