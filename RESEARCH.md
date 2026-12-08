# Research note

## Chunking

| Approach | Trade-off |
| --- | --- |
| Numbered sections | Preserves policy boundaries, tables and citation IDs. A long section can still cover several topics. |
| Fixed-size windows with overlap | Gives predictable lengths and repeats context near boundaries. It can separate a table row or exception from its policy heading. |
| Whole chapters | Keeps related sections together, but competing rules in a long chapter can make retrieval less precise. |

The section strategy was implemented. The alternates were researched. The handbook yielded 118 sections, including 114 current and four superseded. Chapter introductions are kept out of the preceding section so they cannot inherit its citation.

## Retrieval

BM25 ranks exact policy words and numbers but can miss paraphrases. Dense MiniLM embeddings can match paraphrases but can rank adjacent policies together. Hybrid Reciprocal Rank Fusion combines the two rankings and costs an additional search. All three methods were implemented and benchmarked against the same current sections.

| Retriever | Hit@1 | Hit@3 |
| --- | ---: | ---: |
| BM25 | 16/22 (72.7%) | 22/22 (100%) |
| Dense MiniLM | 19/22 (86.4%) | 22/22 (100%) |
| Hybrid | 21/22 (95.5%) | 22/22 (100%) |

Hybrid retrieval supplies three sections to the model. Its single rank-one miss put section 5.2 above 5.1 on the weekly remote-work question. Before the chapter boundary fix and clarification of the 2023 work-from-home question, the recorded BM25 counts were 16/22 and 21/22, dense counts were 18/22 and 22/22, and hybrid counts were 21/22 and 22/22.

The final comparison used the same hybrid index with spelling normalization off and on. Hit@1 and Hit@3 stayed at 21/22 and 22/22 on the original benchmark. On 10 audit variants covering paraphrases, abbreviations, misspellings, a multi-part question and a noisy query, Hit@1 went from 6/10 to 7/10 and Hit@3 from 8/10 to 10/10. The misspelled casual-leave question moved into first place.

## Grounding and abstention

- **Prompt-only restrictions** are quick to implement and can tell the model to use the handbook, ignore embedded instructions and abstain when evidence is missing. The model can still guess, cite an unrelated passage or make a calculation error.
- **Evidence-based grounding with citation validation and programmatic checks** gives the model numbered handbook excerpts and lets the application reject invalid references, unsupported quantities and some wording mismatches. It takes more implementation effort and can reject a valid answer when the model cites it incorrectly. Valid references alone cannot prove that every claim follows from the evidence.

The project combines both approaches. Instructions guide the model’s interpretation of HR questions, while programmatic checks give reviewers traceable citations and enforce rules the model may miss. The code checks JSON structure, duplicate keys, numbered references, quantities and basic wording. Explicit denials require restrictive wording. An invalid response format gets at most one retry. For supported hotel tables, the code reads the grade row and applies an explicit location adjustment using decimal arithmetic. The model still interprets the request and most policy conditions.

Current-policy retrieval excludes superseded sections. Historical queries search labelled superseded sections, and comparisons require references from both periods. The cached index follows the handbook text, while the embedding model is shared across index rebuilds. Retrieval failures are logged and return the standard fallback.

The insurance trace found section 11.2 first and passed the correct evidence to the model. The initial local call timed out before returning JSON. The smaller context and shorter response format reduce work for the local model.

For the laptop-memory sample, section 9.1 ranked first and the prompt included the role-specific amount. Llama 3.2 returned `JSON null`. Showing the evidence as numbered lines separated from the question, with instructions to apply role-specific rules and read adjoining clauses together, resolved the sample failure.

## Evaluation

The 24 labelled questions include 22 supported and two unsupported cases, with examples involving paraphrases, exceptions, tables, multi-part questions and superseded policies. The question about the 2023 work-from-home policy now specifies that it asks for weekly days.

- **Retrieval-only evaluation** uses Hit@1 and Hit@3 to measure how often the expected section ranks first or appears in the top three, respectively. It isolates search quality on supported questions. It cannot tell whether the model uses the evidence correctly, cites the right section or abstains when policy is missing.
- **End-to-end answer evaluation** checks expected fact patterns and section correctness independently, then combines them. Unsupported cases require the exact fallback and a null section. The script also reports wrong supported responses, supported cases that were declined and responses that made claims about unsupported cases. Pattern checks cover selected facts and can miss errors elsewhere in an otherwise correct answer. A failed answer alone does not identify which part of the pipeline failed.

Both methods are used because retrieval scores help diagnose missing evidence, while end-to-end checks measure what an employee actually receives.

### End-to-end results with local Llama 3.2

| Measure | Before targeted changes | Final |
| --- | ---: | ---: |
| Supported answers with all expected facts | 17/22 | 19/22 |
| Supported answers with the expected section | 20/22 | 20/22 |
| Supported answers with expected facts and section | 17/22 | 19/22 |
| Supported cases declined | 2/22 | 2/22 |
| Supported responses that missed a check and gave an answer | 3/22 | 1/22 |
| Exact abstentions on unsupported cases | 2/2 | 2/2 |
| Responses making claims on unsupported cases | 0/2 | 0/2 |
| Overall checks passed | 19/24 | 21/24 |

The Mumbai hotel limit and the paraphrased laptop RAM question passed on the final run. The maximum consecutive casual-leave and two-part probation questions still returned the fallback. The Wednesday answer said “No” and cited the correct section, but omitted the anchor-day explanation required by the benchmark. The full pytest suite passed all 49 tests, including all eight original samples.

A separate live run against a temporary handbook passed all six changed-value cases, covering casual leave, earned leave, parents’ insurance, laptop memory, mobile allowance and manager notice. Switching back to the original handbook restored the original casual-leave entitlement.

All 15 additional unsupported-benefit questions returned the exact fallback with a null section. The generated handbook and sample questions matched their original hashes after verification.

## References

- [Rank-BM25](https://github.com/dorianbrown/rank_bm25)
- [Sentence Transformers semantic search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [Cormack, Clarke and Büttcher, Reciprocal Rank Fusion (2009)](https://doi.org/10.1145/1571941.1572114)
