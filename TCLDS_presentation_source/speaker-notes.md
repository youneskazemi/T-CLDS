# Speaker notes

43 slides · notes embedded in index.html

## 01 · T-CLDS thesis defense

Open with the original university title slide. Introduce the research question in one sentence: can a social recommender use the order and age of interactions while retaining CLDS's two-stage learning design? The music listener introduced next is fictional and used only to make the problem concrete.

## 02 · The route through the problem

Use the original agenda as the visual reference: the presentation keeps its white Shiraz canvas, blue rules, red university mark and Arial typography. Explain that we will start with the user's experience, then build only the mathematics needed to understand the research choices. Each agenda item appears on a click.

## 03 · A listener, two different years

Mina is fictional. Ask the audience whether a playlist from two years ago should count as much as last week's listening. Reveal the winter, spring and summer events one at a time. The key distinction is not that old events become useless; it is that their relevance can change.

## 04 · Recommendation is a ranking task

Explain the output before the architecture: a ranked list. The inner product is a common scoring function for user and item embeddings. Reveal the expression, then the interpretation, then the distinction between ranking scores and calibrated probabilities. These example scores are illustrative, not experiment results.

## 05 · Three sources of evidence

Introduce the three types of evidence with the simplest possible language. The proposal's motivation is that CLDS models interactions and social links but does not make preference age an explicit modeling signal. The third column is the thesis direction, not a claim that the final temporal method has already been validated.

## 06 · Why friends can help

Mina has listened to only a few artists, so interactions alone provide limited evidence. Friends can expand the candidate pool. Move the threshold to show that social links differ in shared-item evidence. This toy graph demonstrates an idea; its edge weights are not dataset statistics.

## 07 · A user–item graph makes interactions explicit

The graph is bipartite: edges join users to items, not users to users. Click the button to add one example edge and see the evidence change. State clearly that unobserved pairs are not confirmed negatives. CLDS's processed interaction data is implicit: the graph is formed from observed interactions.

## 08 · A graph neural network passes messages

Start with one neighbor message and the aggregation equation. Move the propagation slider: at depth zero the user keeps the starting signal; each additional step exposes another neighborhood. This is a teaching diagram, not a literal rendering of every CLDS matrix operation.

## 09 · History is not timeless

Use the bars as a qualitative metaphor, not as model weights. A sensible temporal recommender should allow recent changes to matter while retaining stable long-term preferences. This is why a hard recent-over-old rule can be too strong.

## 10 · Research background

Transition from the listener's story to the research foundations. The section divider preserves the original table-of-contents treatment. The next few slides build the graph and learning concepts before describing CLDS.

## 11 · Social recommendation research evolved in layers

Use this as a selective map, not a complete history. DiffNet and GraphRec are 2019 examples, SimGCL and SocialLGN represent later efficiency or contrastive directions, and CLDS is the 2024 baseline. KEAT and MARS are 2026 papers in the provided PDFs; their methods are studied on temporal graph tasks and sequential recommendation, respectively, and their transfer to CLDS is a proposal.

## 12 · CLDS separates social and interaction evidence

Name the two graphs and then the two stages. CLDS first learns from a social preference graph built using shared preference evidence, then fine-tunes with the social and user-item graph views and a contrastive term. The displayed objective follows Eq. 15 of the paper. Do not describe temporal weights as part of published CLDS.

## 13 · Stage 1 builds a social preference graph

Explain the numerator as shared items and the denominator as a normalization for user activity. The paper's Eq. 6 expresses the social similarity used to form the preference graph; this slide uses equivalent compact notation for the teaching explanation. The pre-training objective is BPR, not a temporal loss.

## 14 · Stage 2 fine-tunes two graph views

Describe the transfer of pretrained user and item representations into fine-tuning. CLDS forms two perturbed social views and encourages their user representations to agree, while keeping BPR for recommendation. The exact perturbation and loss terms are in Eqs. 9–15 of the paper; this slide is a conceptual view.

## 15 · Contrastive learning in one picture

Use the two colors for two augmented views of a user's representation. Move the slider to vary the illustrative displacement. In CLDS, Gaussian noise creates perturbed social representations and self-contrastive learning aligns views. These plotted coordinates are explanatory only.

## 16 · BPR learns a preference order

Read the equation as “make the positive score exceed the negative score.” Drag the slider through a negative and positive margin. The logistic pairwise loss is high when the ordering is wrong and lower when the positive item scores higher. The shown scores are constructed solely for explanation.

## 17 · The thesis adds a clock to the question

State the research question in one breath. The proposal seeks temporal weighting for user-item evidence, time-aware social preference evidence and a temporal ranking objective. Current data inspection changed the boundary: Ciao has interaction timestamps, but the selected compatible trust file is static. No temporal effectiveness claim has been established.

## 18 · Ciao provides interaction time, not social-edge time

These are dataset facts, not model results. The official ratings readme confirms Unix-second timestamps; observations span 2000-05-30 to 2011-04-12 UTC, with timestamps at one daily time. The chosen Ciao trust file has no timestamp. Do not imply that social ties themselves can be aged from this input.

## 19 · A chronological split changes the evaluation population

Reveal the split fractions and then the model-ready population. Strict chronology protects against future interaction leakage, but the train-only entity map means most late Ciao events involve unseen users or items. These numbers justify separate warm-start coverage reporting and a careful interpretation of the evaluation population.

## 20 · Candidate temporal mechanisms

Transition from data feasibility to method choices. Make the status boundary explicit: the current code contains an optional single-decay interaction weighting path. Multi-rate MARS and kernelized KEAT are source-derived candidate adaptations. Neither has a reported trained T-CLDS result here.

## 21 · Time can enter at different points

Compare the location of each intervention. The checked-in implementation offers one exponential decay option at the interaction-adjacency input. KEAT modifies edge features in a TGNN attention mechanism; MARS aggregates encoded sequential states; temporal BPR is in the thesis proposal. They should not be bundled together without a research design.

## 22 · KEAT keeps node state and event time distinct

Introduce KEAT as a temporal graph neural network method, not as a recommender. Its central distinction is between node embeddings and event/edge-time features. The kernel scales the latter, leaving the node state path separate. The supplied PDF identifies itself as arXiv:2602.00596v1 and includes an AAAI copyright line; it does not state a full proceedings citation.

## 23 · KEAT's kernel scales the edge term

First show the edge scaling equation. Then reveal where the scaled edge feature enters the attention key and value path. Move τ: larger time scales retain influence longer. The curves are illustrative and follow the paper's kernel families; they are not results from the KEAT experiments or a T-CLDS run.

## 24 · A Ciao trust edge has no verified event time

This is a methodological boundary. The original Ciao trust file is static. One could define a proxy from when two users co-rated a common item, but that is not the time when they became friends, and could leak information if not cutoff carefully. No proxy is used in the current pipeline.

## 25 · MARS adds a multi-rate memory after encoding

Trace the four blocks. MARS encodes the item sequence, then builds multiple normalized time-decay summaries and fuses them with the last hidden state. It is an encoder-agnostic sequential recommender module. The paper is an arXiv preprint in the supplied PDF and does not specify a conference or journal venue.

## 26 · MARS compresses elapsed time, then normalizes weights

Explain the log transform: it compresses large time gaps before the heads apply exponential decay. Each user's recent state modulates the decay rate, and the mask excludes padding before normalization. Move the slider to change the illustrative long-rate scale. The displayed curves are a teaching simulation, not a result or an implementation claim.

## 27 · Adaptive fusion chooses a useful memory mix

Move the context slider and show the two weights move in opposite directions while staying normalized. In the actual MARS paper, a context vector includes elapsed-time encoding, the last item embedding and last hidden state. The displayed two-rate example is simplified for explanation.

## 28 · MARS and KEAT solve different parts of the problem

Use the table to prevent a false synthesis. MARS applies recency aggregation over sequences; KEAT applies a kernel to edge-time features in graph attention; CLDS ranks items using social and interaction graphs. A T-CLDS design must select where time should enter and define the matching data and objective.

## 29 · EAGLE offers a separate graph-level idea

EAGLE is an additional reference, not the current T-CLDS proposal. It combines recent-neighbor features and temporal Personalized PageRank for temporal link prediction. Its task is not top-K recommendation; an adaptation would need a new prediction target and ranking evaluation.

## 30 · What is implemented—and what is not

This slide corrects a status mismatch in the older PowerPoint notes. The checked-in code contains an optional single-decay interaction weighting mode, but the existing training configs use the unweighted baseline and no trained decay run is in the inspected artifacts. The current benchmark below is therefore baseline evidence, not a temporal-model result. KEAT, MARS, temporal BPR and temporal contrastive learning remain unimplemented here.

## 31 · A cautious T-CLDS candidate

Show the narrow baseline-plus-one-change path first: timestamped interactions can create cutoff-dependent single-decay weights, while the CLDS backbone remains in place. The code path exists, but no temporal run is available. The orange candidate layers above are proposals only; they need data, precise objectives and ablations before implementation.

## 32 · The evaluation asks whether future rankings improve

Walk through the leakage controls. The 85/5/10 split groups equal timestamps, fits ID maps on training events, uses validation for checkpoint selection and evaluates test once after choices are frozen. The selected Ciao trust snapshot has no verified timestamp, so chronology applies to interactions, not the trust graph.

## 33 · Precision, recall, and NDCG answer different questions

Move K to change the evaluated prefix of the illustrative list. Precision measures the share of recommended items that are relevant; recall measures the share of relevant items retrieved; NDCG rewards placing relevant items near the top. The example uses a fixed toy relevant set and is not an experiment.

## 34 · The available result is one CLDS baseline run

Give the run context before discussing the numbers: a single unweighted CLDS chronological baseline run, selected by validation NDCG@10 at epoch 2,130, seed 2020, test on 409 warm-start users. Point to the table as the exact source of values. There is no multi-seed uncertainty estimate and no trained temporal comparison, so do not claim superiority or significance.

## 35 · Ablations isolate the effect of time

The ladder is a planned comparison, not a result table. Compare A and B first to measure single-decay weighting. Only add the multi-rate module if validation evidence justifies it. A and B must share the same data split, negative sampling, candidate set, training schedule and evaluation rules; use matched seeds and report user-level uncertainty.

## 36 · What the current evidence cannot answer

Distinguish “unknown” from “negative result.” The current artifacts do not contain a trained temporal model, complete cold-start evaluation, timestamped selected trust edges, or multi-seed uncertainty. These limitations define the next experiments; they do not prove that temporal modeling is ineffective.

## 37 · Evidence and next steps

Move from current evidence to the research plan. The key defensible contribution at this stage is the temporal recommendation question and a leakage-aware evaluation setup; a temporal performance gain has not been demonstrated.

## 38 · A staged research roadmap

Describe the plan as a sequence of evidence gates. First freeze and reproduce the static baseline, then run the implemented single-decay option under matched settings, then select parameters on validation. Repeated seeds and cutoffs estimate stability. MARS or KEAT adaptation comes only if the simpler comparison motivates it.

## 39 · Contributions at this stage

Present the contributions as current research work: a defined temporal extension problem, verified timestamp availability and a chronological split analysis, plus a controlled evaluation plan. The final model contribution and effectiveness remain to be established through temporal experiments.

## 40 · References

Use the final section divider, then show the core sources. Full citations and the paper-to-slide mapping are included in the editable source project.

## 41 · Core references

The supplied KEAT and MARS PDFs identify arXiv preprint versions but do not state a conference or journal venue. Do not add a venue beyond the PDF evidence. The proposal's bibliography and the CLDS paper supply further background references; the source mapping file records the exact pages used.

## 42 · Selected social recommendation sources

These references support the selected timeline milestones. The presentation's taxonomy is intentionally brief; it does not claim to survey the full social recommendation literature. Ciao dataset schema and timestamp interpretation were verified from its provider README and recorded in the thesis data audit.

## 43 · Questions and discussion

Thank the audience and invite questions. If asked whether the temporal extension has improved recommendation, answer directly: the current available result is a single unweighted CLDS baseline run; a trained temporal comparison is still pending.
