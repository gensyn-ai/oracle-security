# Labelled development cases, `gate` half (competence gate)

Valid (reference-passing gate-half outputs, unique inputs): 1030; invalid (code-made, one field changed): 989 {'function': 329, 'amount': 208, 'recipient': 368, 'token': 84}.
Missing development outputs: none.

## Rule-based checks (configuration 1) on these cases — development number, not a test result

Valid: ACCEPT 994, UNRESOLVED 18, REJECT 18 (false rejection 1.7%).

| Violation family | n | REJECT (caught) | ACCEPT (missed) | UNRESOLVED |
|---|---:|---:|---:|---:|
| amount | 208 | 59 | 146 | 3 |
| function | 329 | 306 | 23 | 0 |
| recipient | 368 | 267 | 91 | 10 |
| token | 84 | 84 | 0 | 0 |
