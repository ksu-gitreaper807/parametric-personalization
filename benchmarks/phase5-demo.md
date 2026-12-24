# Paired personalization benchmark

Tesla T4 · Qwen/Qwen2.5-1.5B-Instruct · revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` · float16.
Dataset `synthetic-v1`, test split, 1 synthetic users.
Dataset SHA-256 `9c96f64b3f51d4ea670d59a70a1fed606c38e78b90d4995956434a99a7136519`.

## Exact generated answers

| Metric | Arm | Correct | Cases | Parse failures | Missing explanation fields |
| --- | --- | ---: | ---: | ---: | ---: |
| preference prediction | A | 0 | 1 | 0 | 0 |
| preference prediction | B | 0 | 1 | 0 | 0 |
| preference prediction | C | 0 | 1 | 0 | 0 |
| preference prediction | D | 0 | 1 | 0 | 0 |
| preference prediction | W | 0 | 1 | 0 | 0 |

## Constrained choice scores

These scores force a choice among the listed labels after a fixed JSON prefix. The margin is the logit of the expected label minus the best alternative.

| Arm | Correct | Cases | Median margin |
| --- | ---: | ---: | ---: |
| A | 0 | 1 | -1.781 |
| B | 0 | 1 | -3.906 |
| C | 0 | 1 | -1.031 |
| D | 0 | 1 | -2.891 |
| W | 0 | 1 | -1.062 |

## Paired preference contrasts

Wins and losses use exact generated answers on project choice and generalization tasks. Ties include cases where both arms miss.

| Contrast | Wins | Ties | Losses |
| --- | ---: | ---: | ---: |
| C vs A | 0 | 1 | 0 |
| B vs C | 0 | 1 | 0 |
| D vs B | 0 | 1 | 0 |
| D vs C | 0 | 1 | 0 |
| C vs W | 0 | 1 | 0 |

## Inference feasibility

Values are medians across requests. The CUDA peak includes resident model weights. Generation excludes adapter activation and constrained option scoring.

| Arm | Input tokens | Output tokens | Context used | Generation (s) | Tokens/s | Peak allocated (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 186.0 | 133.0 | 0.568% | 4.700 | 28.30 | 2.900 |
| B | 509.0 | 77.0 | 1.553% | 4.556 | 16.90 | 2.928 |
| C | 186.0 | 78.0 | 0.568% | 3.811 | 20.47 | 2.902 |
| D | 509.0 | 74.0 | 1.553% | 3.228 | 22.93 | 2.931 |
| W | 186.0 | 59.0 | 0.568% | 2.597 | 22.72 | 2.904 |

## Adapter training

| User | Objective | Seconds | Peak allocated (GiB) | Adapter bytes | Last validation loss |
| --- | --- | ---: | ---: | ---: | ---: |
| user-02 | sft | 6.059 | 3.632 | 2193720 | 1.7691 |
| user-03 | sft | 6.352 | 3.632 | 2193720 | 2.1214 |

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
