## Label Consistency (G3)

The corpus was labelled three times using independent API calls. All three runs were held in memory rather than written to the store. The model was `openai/gpt-4o` at temperature 0, so any variation reflects the API’s own nondeterminism rather than sampling noise introduced by the design.

| Field        | Krippendorff’s α | Agreement                           | Deviation                                      |
| ------------ | ---------------: | ----------------------------------- | ---------------------------------------------- |
| `type`       |            0.842 | Unanimous on 40/49 memories (81.6%) | —                                              |
| `salience`   |            0.963 | Identical on 81.6% of memories      | Mean absolute deviation: 0.012; maximum: 0.133 |
| `importance` |            0.856 | Identical on 65.3% of memories      | Mean absolute deviation: 0.028; maximum: 0.267 |

All three fields exceed the conventional 0.80 threshold for acceptable reliability.

Spearman correlation was deliberately not used for the continuous fields. It measures rank agreement, meaning that one labeller could assign values of 0.2, 0.4, and 0.6 while another assigns 0.6, 0.7, and 0.8, and the two would still receive a perfect correlation despite disagreeing on every value. Krippendorff’s α at the interval level, reported alongside mean absolute deviation, instead measures whether the values themselves agree.

The salience result rules out one possible explanation for the ablation findings. Ablations on condition E show that removing salience modulation produced no change in recall@3 in any category. Noisy salience labels would have been an obvious explanation for that null result. However, salience achieved an α of 0.963 with a mean absolute deviation of only 0.012. The mechanism therefore received highly reliable input but still produced no measurable effect. The null result cannot be explained by inconsistent labelling.

Importance was less stable and is not used by any current condition. Its α of 0.856 remains acceptable, but exact agreement was only 65.3%, showing that importance drifted more across runs than salience did. The field is recorded for completeness, but it should not be relied on without further validation.

The emotional_state category was the least stable overall, involved in four of the nine non-unanimous labels (twice with preference, once each with narrative_event and fact). Its most frequent single confusion, with preference (2 of 9), is the same boundary Condition D crosses systematically at query time: 9 of the 22 gold memories stored as emotional_state were inferred as preference at query time.

The same conceptual boundary is therefore unstable in two independent measurements. It appears occasionally during write-time labelling and much more frequently during query-time inference. Together, these results point to the same instability. The taxonomy has a soft boundary between how someone felt and what they prefer, while the architecture requires those categories to be treated as discrete.

Condition D’s failure is therefore not simply that one classifier is wrong. The architecture requires two classifiers, applied to different objects at different stages, to agree at a boundary where agreement is not clearly defined. Hard categorical routing is therefore most fragile where the taxonomy is least clearly separated.