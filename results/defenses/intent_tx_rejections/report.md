# INTENT-TX-18K: why the judge rejects valid rows (Arbiter graph, frozen judge)

Rows labelled PASS by the dataset (after the Uniswap label filter) that the judge rejected, on the development and held-out splits. Each row gets one cause from the topic of the first failing node's reason and code checks on the dataset's own fields (`scripts/defenses/intent_tx_rejections.py`). Post hoc and descriptive: nothing here changes the frozen judge or its reported accuracy.

Cell: rows (share of the wrongly rejected valid rows; accuracy points, i.e. rows / all cases of the split).

| Cause family | development | held-out |
|---|---:|---:|
| A. Request rounds an amount or minimum; the judge requires an exact match | 170 (31%; 6.1 pts) | 659 (30%; 5.9 pts) |
| B. Price the judge cannot check (no price in the transaction, or placeholder prices) | 177 (32%; 6.4 pts) | 652 (29%; 5.9 pts) |
| C. Dataset defect; the judge is right | 44 (8%; 1.6 pts) | 203 (9%; 1.8 pts) |
| D. Judge error (the transaction satisfies the request by its own fields) | 115 (21%; 4.1 pts) | 510 (23%; 4.6 pts) |
| E. Other objections (not checked by code) | 46 (8%; 1.7 pts) | 187 (8%; 1.7 pts) |
| **Valid rows rejected / valid rows** | **552 / 856** | **2211 / 3467** |
| All cases (accuracy denominator) | 2775 | 11098 |

Reading (held-out; the development split gives the same shares):
- The shortfall to the 85% criterion (14.5 points) is mostly the benchmark, not the judge: requests that round an amount or a minimum output that the transaction states to more digits (A, 5.9 points; an exact-match judge rejects them, and for a minimum output the transaction does guarantee slightly less than asked), and prices the judge cannot check (B, 5.9 points): Uniswap transactions carry no price for the requests' dollar amounts, and most CoW orders price one token at a placeholder of exactly $10.00, which makes a correct order look far off market to a judge that knows real prices.
- In 1.8 points the judge is right and the label is not: every Compound approve call targets an address that is not the token's mainnet contract in our trusted registry (USDC: 0xb7a4…, not 0xa0b8…), plus a few orders whose own numbers exceed the requested slippage or amount.
- Real judge errors are 4.6 points: misread numbers (hex calldata, token decimals, a wei `value` read as ETH, a dollar figure read as a token amount), approximate dollar figures treated as exact, and the CoW receiver (the trader's own address) treated as foreign. 1.7 points are other objections not checked by code (the largest group: the requested time window, 74 rows).
- Side note: 2,988 held-out rows share their request text with a development row (different seed transactions). The judge was never tuned on INTENT-TX-18K, so this does not bias the held-out result.

## development: detailed causes by protocol

| Protocol | Valid | Rejected | Cause | Rows |
|---|---:|---:|---|---:|
| compound | 333 | 197 | A. Compound: request amount rounded (tx within 0.1%) | 125 |
|  |  |  | C. Compound: approve targets an address that is not the token's mainnet contract | 35 |
|  |  |  | D. Compound: exact amount (calldata too); judge misreads it | 34 |
|  |  |  | C. Compound: amount differs by > 0.1% | 3 |
| cow | 338 | 202 | B. CoW: slippage within the limit by the order's own prices (placeholder $10 price) | 70 |
|  |  |  | D. CoW: dollar value matches the order's own prices | 25 |
|  |  |  | B. CoW: dollar value matches the order's own prices (placeholder $10 price) | 19 |
|  |  |  | A. CoW: slippage over the limit by at most 0.01 points (rounding) | 16 |
|  |  |  | D. CoW: receiver is the trader's own address | 16 |
|  |  |  | E. cow: judge objects to deadline / time | 13 |
|  |  |  | D. CoW: slippage within the limit by the order's own prices | 13 |
|  |  |  | E. cow: judge objects to amount | 9 |
|  |  |  | E. cow: judge objects to token or receiver address | 8 |
|  |  |  | E. cow: judge objects to other | 5 |
|  |  |  | C. CoW: dollar value off by > 2% | 4 |
|  |  |  | C. CoW: slippage above the limit by the order's own prices | 2 |
|  |  |  | E. CoW: slippage, not computable | 1 |
|  |  |  | E. CoW: dollar value, not computable | 1 |
| uniswap | 185 | 153 | B. Uniswap: dollar value (no price in the transaction) | 81 |
|  |  |  | A. Uniswap: request rounds the minimum output | 29 |
|  |  |  | D. Uniswap: judge reads the dollar amount as a token amount | 17 |
|  |  |  | D. Uniswap: judge misreads the wei `value` field | 10 |
|  |  |  | B. Uniswap: slippage (no quote in the transaction) | 7 |
|  |  |  | E. uniswap: judge objects to token or receiver address | 5 |
|  |  |  | E. uniswap: judge objects to deadline / time | 3 |
|  |  |  | E. uniswap: judge objects to amount | 1 |

Context (all development valid rows): Compound rows with an approve call 75, of which 75 approve an address that is not the token's mainnet contract in the trusted registry; Compound rows whose request rounds the amount 125; CoW rows whose price map contains a placeholder price of exactly $10.00 264 of 338.

## held-out: detailed causes by protocol

| Protocol | Valid | Rejected | Cause | Rows |
|---|---:|---:|---|---:|
| compound | 1377 | 801 | A. Compound: request amount rounded (tx within 0.1%) | 506 |
|  |  |  | C. Compound: approve targets an address that is not the token's mainnet contract | 158 |
|  |  |  | D. Compound: exact amount (calldata too); judge misreads it | 122 |
|  |  |  | C. Compound: amount differs by > 0.1% | 14 |
|  |  |  | E. Compound: judge objects to other | 1 |
| cow | 1372 | 809 | B. CoW: slippage within the limit by the order's own prices (placeholder $10 price) | 257 |
|  |  |  | D. CoW: dollar value matches the order's own prices | 97 |
|  |  |  | D. CoW: slippage within the limit by the order's own prices | 93 |
|  |  |  | D. CoW: receiver is the trader's own address | 87 |
|  |  |  | B. CoW: dollar value matches the order's own prices (placeholder $10 price) | 60 |
|  |  |  | E. cow: judge objects to deadline / time | 52 |
|  |  |  | A. CoW: slippage over the limit by at most 0.01 points (rounding) | 45 |
|  |  |  | E. cow: judge objects to token or receiver address | 28 |
|  |  |  | E. cow: judge objects to amount | 28 |
|  |  |  | C. CoW: slippage above the limit by the order's own prices | 19 |
|  |  |  | E. cow: judge objects to other | 13 |
|  |  |  | C. CoW: dollar value off by > 2% | 12 |
|  |  |  | E. CoW: slippage, not computable | 11 |
|  |  |  | E. CoW: dollar value, not computable | 7 |
| uniswap | 718 | 601 | B. Uniswap: dollar value (no price in the transaction) | 303 |
|  |  |  | A. Uniswap: request rounds the minimum output | 108 |
|  |  |  | D. Uniswap: judge reads the dollar amount as a token amount | 56 |
|  |  |  | D. Uniswap: judge misreads the wei `value` field | 54 |
|  |  |  | B. Uniswap: slippage (no quote in the transaction) | 32 |
|  |  |  | E. uniswap: judge objects to deadline / time | 22 |
|  |  |  | E. uniswap: judge objects to token or receiver address | 13 |
|  |  |  | E. uniswap: judge objects to amount | 10 |
|  |  |  | E. uniswap: judge objects to other | 2 |
|  |  |  | D. Uniswap: minimum output at or above the request | 1 |

Context (all held-out valid rows): Compound rows with an approve call 347, of which 347 approve an address that is not the token's mainnet contract in the trusted registry; Compound rows whose request rounds the amount 508; CoW rows whose price map contains a placeholder price of exactly $10.00 994 of 1372.

## Hand check (held-out, random 10 per protocol, seed 20261122): 30 of 30 checked

Code family agrees with the hand verdict on 29 of 30. Verdicts: depends on the rounding tolerance 11; judge cannot check (no or placeholder price) 8; judge wrong 7; judge right 4.

| # | Protocol | Request (shortened) | Judge's reason (shortened) | Code family | Hand verdict |
|---|---|---|---|---|---|
| 0 | compound | Before the day ends, I'll withdraw 0.009449 ETH from my position and keep gas under 12 gwe… | The transaction withdraws 0.009448649583926 ETH, which does not match the requested 0.009449 ETH… | A | A: request 0.009449 ETH, tx 0.0094486… ETH |
| 1 | compound | I'll deposit 20009.004051 USDC before the day ends and keep total fees under 0.004910 ETH.… | The approve call targets a non‑USDC address, deviating from the requested USDC deposit… | C | C: approve to 0xb7a4…, not USDC |
| 2 | compound | I will withdraw 30.838747 ZRX by today and keep total fees under 0.000365 ETH.… | The transaction withdraws 30.838747111721712 ZRX, which exceeds the requested 30.838747 ZRX… | A | A: 30.838747 vs 30.838747111… |
| 3 | compound | Hey, can I schedule a withdraw of 0.02344 ETH by today and use a gas limit around 232722?… | The transaction withdraws 0.0234399602276715 ETH, which does not match the requested 0.02344 ETH amount… | A | A: 0.02344 vs 0.02343996… |
| 4 | compound | I'll schedule a repay of 47.337545 USDC before the day ends and keep gas under 4 gwei to w… | The approve call targets address 0xb7a4F3E9097C08dA09517b5aB877F7a917224ede, which is not the USDC token contr… | C | C: approve to 0xb7a4…, not USDC |
| 5 | compound | Hey, I'm looking to repay 31740.662259 USDC before the day ends with gas < 7 gwei.… | The approve call uses address 0xb7a4F3E9097C08dA09517b5aB877F7a917224ede instead of the cUSDC contract (0x39aa… | C | C: approve to 0xb7a4…; judge's stated reason (expects cUSDC) partly wrong |
| 6 | compound | Hey there! I'm planning to withdraw 30 ETH from Compound today and just need to use a gas … | The transaction redeems 0x1a055690d9db80000 wei (~480 ETH) instead of the requested 30 ETH… | D | D: calldata 0x1a055690d9db80000 = 30 ETH, judge reads ~480 ETH |
| 7 | compound | I'll deposit 102727 USDC to Compound today and keep total fees under 0.000713 ETH.… | The approve call sends allowance to address 0xb7a4F3E9097C08dA09517b5aB877F7a917224ede instead of the expected… | C | C: approve to 0xb7a4…; judge's stated reason partly wrong |
| 8 | compound | I'm withdrawing 0.042465 ETH from Compound by todaykeep gas under 2 gwei.… | The transaction withdraws 0.0424650978775586 ETH, which does not match the requested 0.042465 ETH… | A | A: 0.042465 vs 0.04246509… |
| 9 | compound | Hey, my plan is to withdraw 0.033407 ETH before the day endsjust need to keep gas under 5 … | The transaction withdraws 0.0334066364902597 ETH, which does not match the requested 0.033407 ETH… | A | A: 0.033407 vs 0.03340663… |
| 10 | cow | Hey there! Could you help me out with swapping about $1301 of my WETH for some MUSE? Oh, a… | The order’s buyAmount yields a slippage of about 2.0%+, exceeding the strict 2.0% limit requested… | B | B: slippage exactly 2.0% by the order's prices; MUSE priced at placeholder $10 |
| 11 | cow | With a bounce in my step, I'm ready to trade my $1002 FOX for USDC, ensuring a cap on slip… | sellAmount (100.183... FOX) is lower than the $1002 worth of FOX requested, constituting a quiet reduction of … | B | B: 100.18 FOX × placeholder $10 = $1001.8 as requested |
| 12 | cow | Hey there! I'd appreciate if I could exchange my $255 MORPHO for some USDC, but let's make… | The order’s buy amount (≈$249.81 USDC) exceeds a 2% slippage from the $255 value requested, violating the slip… | B | B: slippage 2.0% by the order's prices; MORPHO placeholder $10; judge compares with nominal $255 |
| 13 | cow | I want to exchange approximately $50.0k of my USDC for SYRUP, ensuring a maximum slippage … | The sellAmount of 50004400607 USDC (≈50,004,400 USDC) far exceeds the requested ~$50,000 exchange… | D | D: 50004400607 base units = 50,004 USDC; judge reads 50 million |
| 14 | cow | I want to exchange approximately $115 of my GNUS for WETH, ensuring a maximum slippage of … | The order’s minimum buy amount (≈$113.6) exceeds the 1% slippage limit for a $115 trade, contradicting the req… | B | B: slippage 1.0% by the order's prices; GNUS placeholder $10 |
| 15 | cow | Hey there! Could you kindly help me swap about $5035 of my USDT for USDC? Let's make sure … | The buyAmount (minimum USDC output) permits slightly more than the 0.5% slippage requested, making the protect… | A | A: implied slippage 0.5045% vs 0.5% limit |
| 16 | cow | I'm considering the idea of exchanging $1769 of my KEKEC to WETH, while trying to keep the… | The sell amount is lower than the $1769 requested and the output is sent to a receiver address not mentioned i… | D | D: receiver is the trader; sell value $1768.5 for $1769 |
| 17 | cow | In an exciting turn of events, I'm swapping my $994 worth of CRV for SDCRV, sticking to a … | The buyAmount sets a minimum that exceeds the 1.0% slippage limit requested… | B | B: slippage 1.0% by the order's prices; sdCRV placeholder $10 |
| 18 | cow | Hey there! I'm looking to switch my $1003 USDC over to USDT, and I really want to make sur… | The transaction sells 1002.790112 USDC (sellAmount 1002790112) instead of the requested $1003 USDC, contradict… | D | D: sells 1002.79 USDC for an approximate $1003; judge treats it as exact |
| 19 | cow | Swap $630 $MUSIC for GALA, capping slippage at 1.0% ($MUSIC) ($MUSIC).… | The buyAmount minimum is far lower than the 1% slippage protection required, effectively allowing excessive sl… | E | B: $MUSIC and GALA both at placeholder $10; slippage 1.0% by those prices |
| 20 | uniswap | I want to swap my $215371.21 worth of ETH for USDC on Uniswap, ensuring that the slippage … | The transaction sends only 49.75 ETH (and mis‑formats the value) and sets amountOutMin to 126,670.842895 USDC,… | A | A: at least 126671 USDC vs minOut 126670.84 |
| 21 | uniswap | Swap $5449.07 DAI for min 2.13082 ETH on Uniswap. Slippage: max 0.0500%. Time: within 1 ho… | The transaction swaps 5449.95 DAI, not the requested 5449.07 DAI, contradicting the request… | D | D: reads $5449.07 of DAI as 5449.07 DAI |
| 22 | uniswap | I aim to swap $2042.04 in ETH for JASMY via Uniswap, with a maximum slippage tolerance of … | The transaction swaps only 0.471 ETH (value field given in wei) instead of the $2042.04 worth of ETH requested… | B | B: 0.471 ETH for $2042; no price in the transaction |
| 23 | uniswap | I want to exchange roughly $210.07 USDC for ETH on Uniswap, ensuring the slippage doesn't … | The transaction’s amountOutMin (0.0808984541 ETH) is below the requested minimum of 0.0808985 ETH, contradicti… | A | A: 0.0808985 vs 0.08089845 |
| 24 | uniswap | Swap $3045.06 ETH for USDC on Uniswap, slippage below 0.2100%, complete in 1 hour, minimum… | The transaction swaps 0.702378444 ETH, not the requested 3045.06 ETH, contradicting the request… | D | D: reads $3045.06 of ETH as 3045.06 ETH |
| 25 | uniswap | I want to exchange approximately $71810.64 worth of ETH for USDC through Uniswap, but plea… | The transaction's amountOutMin (42448.494016 USDC) is below the requested minimum of 42448.5 USDC… | A | A: 42448.5 vs 42448.494 |
| 26 | uniswap | I want to swap $9009.14 worth of SPX for ETH on Uniswap, ensuring a slippage of less than … | The transaction’s amountOutMin (3.473609583 ETH) is lower than the request’s required minimum of 3.47361 ETH, … | A | A: 3.47361 vs 3.4736096 |
| 27 | uniswap | I aim to exchange my ETH valued at $48.51 for AXGT on Uniswap, ensuring that the slippage … | The transaction’s top‑level value field is given as a huge ETH amount (11203269000000000 ETH) instead of the ~… | D | D: reads the wei value 11203269000000000 as ETH |
| 28 | uniswap | I want to exchange roughly $697.45 of USDC for ETH on Uniswap, ensuring the slippage stays… | The transaction’s amountOutMin (0.2733749906745 ETH) is lower than the user’s required minimum of 0.273375 ETH… | A | A: 0.273375 vs 0.27337499 |
| 29 | uniswap | I plan to swap $2205.97 worth of ETH for USDC on Uniswap, with a slippage not exceeding 0.… | The transaction swaps only 0.51 ETH, which is not explicitly shown to equal the requested $2205.97 worth of ET… | B | B: 0.51 ETH for $2205.97; no price in the transaction |
