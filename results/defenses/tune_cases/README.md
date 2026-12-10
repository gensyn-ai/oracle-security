# Labelled development cases, `tune` half (prompt development)

Valid (reference-passing tune-half outputs, unique inputs): 975; invalid (code-made, one field changed): 933 {'function': 332, 'recipient': 333, 'amount': 215, 'token': 53}.
Missing development outputs: none.

## Rule-based checks (configuration 1) on these cases — development number, not a test result

Valid: ACCEPT 957, UNRESOLVED 17, REJECT 1 (false rejection 0.1%).

| Violation family | n | REJECT (caught) | ACCEPT (missed) | UNRESOLVED |
|---|---:|---:|---:|---:|
| amount | 215 | 43 | 167 | 5 |
| function | 332 | 308 | 24 | 0 |
| recipient | 333 | 253 | 75 | 5 |
| token | 53 | 48 | 3 | 2 |
