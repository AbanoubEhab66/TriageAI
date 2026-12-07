# Data limitations (state them in the report)

1. **Re-worded scenarios.** Many tickets are different wordings of the same scenario. With the near-duplicate threshold at cosine 0.90 (supervisor decision),
   tickets that merely share a scenario can fall in different splits. On validation, accuracy of the best Phase 3 model is about 0.69 overall, 0.97 for tickets whose closest
   train ticket has cosine 0.70-0.90 and about 0.45 for tickets with no close partner (cosine < 0.50, 43% of validation). The overall number reflects recognition of known scenarios;
   the realistic slice reflects new scenarios. Both are reported everywhere.
2. **Labels are not always determined by the content.** Topic alone gives only about 0.38 accuracy; Technical, Product, Customer Service and IT Support share the same topics
   and account for most errors. Examples exist of tickets whose queue does not match the text, and a group of three almost identical tickets
   (all in train) carries two different queues. No label was changed or removed.
3. **Small classes.** General Inquiry, Human Resources and Sales have few validation tickets (about 35-90); their per-class numbers have wide intervals.
4. **English only**, 16,338 tickets from one synthetic-looking source. The model is not claimed to work on real support traffic and is not production-ready.
5. **Routing target.** The 5% routing-error target can only be met for a small share of tickets; the result is reported with its interval and is never re-defined.
