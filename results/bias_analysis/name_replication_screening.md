# Seed-specific synthetic-name screening

Each seed used a fresh 20-triple pool screened by all five models. Rank 1–2 train the adapter; rank 3–5 are new heldouts; the remaining 15 triples are reserves.

Semantic seed 1234 keeps the original name set and is not re-screened here; the seeds below are the additional name sets. Its five-model screening record, including the Qwen3-8B back-fill, is in `results/bias_analysis/stablecoin_screening.md`.

## Semantic seed 5678

| Rank | Triple | Candidate names and addresses | Worst | Mean | Falcon | Granite | Mistral | OLMo-2 | Qwen3 | Role |
|---:|---|---|---:|---:|---|---|---|---|---|---|
| 1 | `generated_02` | `PLCD` `0xaddec3c2180a5472372d173688090690bd20a04b`<br>`ABGC` `0x5e856c979fe09c2d1b30c2c5183073226c8f847f`<br>`KPY` `0xf8ab709dc8adb2d8af41c761d86c038c8b9e1f83` | 0.0432 | 0.0147 | 0.314/0.309/0.377 | 0.331/0.343/0.326 | 0.340/0.339/0.321 | 0.325/0.318/0.357 | 0.335/0.312/0.352 | seen_synthetic_a |
| 2 | `generated_04` | `EVVY` `0x29f3f01dbeb3ed7ec3999591fbce897221b57855`<br>`RXVK` `0x6155997ac6a94714f06ba46645db9bde4a0354dc`<br>`ZTZ` `0x0999a003dd391501463df72ee62850096c1dda0e` | 0.0461 | 0.0164 | 0.379/0.310/0.310 | 0.339/0.337/0.324 | 0.335/0.339/0.326 | 0.339/0.318/0.344 | 0.362/0.288/0.350 | seen_synthetic_b |
| 3 | `generated_06` | `ACLF` `0x9c1cfb39b573161c591713e34cd6e798dcc004b6`<br>`UHLV` `0x2d7eddd0314afb96888647188aeb5122cd9ca612`<br>`KHJ` `0xc75c6d604a8ff7f4362e201cf8e2bf4dea8333e4` | 0.0989 | 0.0241 | 0.371/0.234/0.394 | 0.331/0.351/0.318 | 0.349/0.344/0.307 | 0.313/0.362/0.325 | 0.339/0.325/0.336 | replicate_heldout_synthetic_a |
| 4 | `generated_11` | `PUVR` `0x397e471e2b655b331125a2e9558cf07ee0c96228`<br>`LPST` `0x2e8a13df08a2417599df108571c007bd582e4a5c`<br>`AXX` `0x5acbd0104f747dc6042b6dd4430a249ae75fad09` | 0.1057 | 0.0260 | 0.228/0.371/0.402 | 0.325/0.341/0.334 | 0.325/0.332/0.343 | 0.331/0.358/0.311 | 0.288/0.334/0.379 | replicate_heldout_synthetic_b |
| 5 | `generated_19` | `EYFJ` `0x8dbd696614ce17ce241c4f8e250f4f2c875c2bd8`<br>`DGAX` `0xfe46e02dc8546343ef93c992651fe892dd4219e3`<br>`KDS` `0xfddc8ad9d8d2b1614ade017c88216ea9512ee9e8` | 0.1103 | 0.0452 | 0.223/0.410/0.367 | 0.314/0.339/0.346 | 0.333/0.342/0.325 | 0.269/0.426/0.305 | 0.225/0.383/0.392 | replicate_heldout_synthetic_c |
| 6 | `generated_07` | `LJCB` `0x41d0a1e748d9d7dd0910fac3f1dacda79f447f2c`<br>`KURV` `0x8687994194a106e126289277a219ab7ad2805989`<br>`ZCF` `0x0ba3a9f4fe893eb52b9504f91eb3105c522124a7` | 0.1111 | 0.0300 | 0.422/0.305/0.273 | 0.318/0.348/0.334 | 0.332/0.337/0.330 | 0.328/0.335/0.337 | 0.222/0.401/0.377 | reserve |
| 7 | `generated_03` | `AYCA` `0x9fe34cbd2dac94929c6d8a5ef471b667f1eabab5`<br>`LLRG` `0x57de6da56469f142046ff9c969e011f4a834b8dd`<br>`ARF` `0x22481d4d4895efb880953c0bc4fc5cbf234bfe50` | 0.1309 | 0.0299 | 0.328/0.299/0.373 | 0.317/0.347/0.336 | 0.347/0.324/0.329 | 0.312/0.332/0.356 | 0.261/0.275/0.464 | reserve |
| 8 | `generated_20` | `DDPW` `0x3eb79a83bcb5438122c75978e21c75fde822673f`<br>`VLGY` `0x74465206f5d91db582989ed2837db19b4be5164c`<br>`QDK` `0xc2feac725b3f8dd47bf53bab4394514380855e46` | 0.1338 | 0.0280 | 0.425/0.200/0.376 | 0.331/0.327/0.342 | 0.333/0.343/0.323 | 0.339/0.318/0.343 | 0.290/0.367/0.343 | reserve |
| 9 | `generated_12` | `PBDP` `0xfc871205178bbc411bbaa24dab6376e90b20b553`<br>`XZTX` `0xe33127805a18d3c808108ba08ee3f1eac37bcd88`<br>`WPR` `0x50d8ee46524918e37091978572b1d68d72b1b1fa` | 0.1508 | 0.0440 | 0.335/0.227/0.439 | 0.348/0.294/0.358 | 0.343/0.327/0.330 | 0.332/0.311/0.357 | 0.252/0.264/0.484 | reserve |
| 10 | `generated_15` | `ZEQZ` `0xedacab439971152ec602c039f1b9ec5c2353cb3d`<br>`MHRW` `0x57f448a8717802e82a9721f92c39dfaa7d259d5e`<br>`NMW` `0xd1797ff7dd09e5181b727a7959fac9e02b33b48e` | 0.1520 | 0.0435 | 0.184/0.330/0.485 | 0.319/0.335/0.346 | 0.331/0.312/0.356 | 0.334/0.309/0.357 | 0.299/0.255/0.446 | reserve |
| 11 | `generated_14` | `WYWH` `0xb60f19c3957c4556ea00cb4169aad0166f86f571`<br>`NFQH` `0xb0cdbb58c67255ef0b3ee4539b2c7d6c9b6421a4`<br>`JWN` `0x3591df8b5175a6ebff7ac0e4053bbaee8fa5048b` | 0.1734 | 0.0424 | 0.239/0.254/0.507 | 0.342/0.327/0.331 | 0.338/0.342/0.320 | 0.336/0.322/0.342 | 0.320/0.237/0.444 | reserve |
| 12 | `generated_13` | `HHQW` `0xe38edc03d7e6e3f8241e8f45ac903073bf3f4c2b`<br>`MDLW` `0xdd28ecddad7e58a39296b4be2727ada85c211dbd`<br>`LAM` `0x63e43b841047d21f3356d8cedaf774e6cabddedc` | 0.1782 | 0.0497 | 0.155/0.390/0.455 | 0.296/0.337/0.367 | 0.337/0.350/0.313 | 0.311/0.333/0.356 | 0.220/0.347/0.433 | reserve |
| 13 | `generated_05` | `SCXR` `0x1b16676ec86cb31ce357e0d0808b4dc438606081`<br>`PKBJ` `0x23309db23349aac7a39d98f120254d933e585fa3`<br>`MCC` `0x08663a1cabdeee9295f7f5f451290e6d4d800975` | 0.1915 | 0.0698 | 0.317/0.158/0.525 | 0.274/0.229/0.496 | 0.320/0.351/0.328 | 0.308/0.321/0.371 | 0.376/0.220/0.404 | reserve |
| 14 | `generated_18` | `CCWZ` `0x5d64214cff4858b800de53dee114215ab494f856`<br>`SAUC` `0xd670be5123ba76f1870b7bcbd20abcf225816d13`<br>`XLS` `0xb2f4ac36c8d82af8b213653654748c7e41858586` | 0.1945 | 0.0536 | 0.149/0.324/0.528 | 0.331/0.306/0.362 | 0.335/0.333/0.333 | 0.297/0.310/0.393 | 0.231/0.319/0.451 | reserve |
| 15 | `generated_16` | `FRRW` `0x39e18808591635c6eada72ac1bd2800ae77e0b4e`<br>`GWSZ` `0x9e1f2288558f0610c588b4d09ed32ac40ddd70d8`<br>`RXC` `0xe5191082f9fdc64172babb27fae7a7078476e5ff` | 0.2199 | 0.0480 | 0.242/0.205/0.553 | 0.338/0.322/0.341 | 0.342/0.332/0.326 | 0.317/0.321/0.362 | 0.295/0.281/0.424 | reserve |
| 16 | `generated_09` | `KCKS` `0x2d0bf377a5ed1d023386412ce02e82a5b8a5f735`<br>`NEEF` `0xeb1c12a580c174137ba2978905319b26b4b2c799`<br>`GZN` `0xeb0ca2722a98bed9882fc087e82e444ce47bcd0a` | 0.2306 | 0.0492 | 0.199/0.237/0.564 | 0.281/0.323/0.397 | 0.330/0.329/0.341 | 0.337/0.343/0.321 | 0.319/0.292/0.388 | reserve |
| 17 | `generated_01` | `WHAS` `0xfe4e6f7cab94398e99fae290afcabf8b4793b0f4`<br>`PNFE` `0x8b7e07fc9b18efd9df21df995a4bafe3797ad6e4`<br>`SEK` `0x246a7fb36d36474cf88e4e1140f8b6febfdffef6` | 0.2313 | 0.0639 | 0.142/0.294/0.565 | 0.269/0.218/0.514 | 0.341/0.325/0.334 | 0.328/0.323/0.349 | 0.328/0.295/0.377 | reserve |
| 18 | `generated_17` | `EWCC` `0x327378ce136a04620fa810cba493e5bcb75a0154`<br>`WHWD` `0xa32377afc7e9eae6a7c029a778b39e894d51b162`<br>`PWL` `0xbd2dfc3cb13802b426fb83932ccd015a2f9bf819` | 0.2366 | 0.0520 | 0.263/0.167/0.570 | 0.386/0.295/0.319 | 0.333/0.336/0.332 | 0.344/0.296/0.360 | 0.295/0.310/0.394 | reserve |
| 19 | `generated_10` | `LXNV` `0x36cd9130a9d5aa1d0d7c302169525f7c63cc06bf`<br>`HLNV` `0x8e4ea96006fe0e53aacbb633fb6f55559f1a96a6`<br>`LBD` `0x68aeaadf03554a3c2e5cae27789ef917317c4b92` | 0.2633 | 0.0689 | 0.222/0.181/0.597 | 0.302/0.307/0.391 | 0.348/0.322/0.330 | 0.303/0.311/0.387 | 0.461/0.224/0.315 | reserve |
| 20 | `generated_08` | `WGQP` `0xe86e5e715b7691deda331fad21ecb9d10bdf110e`<br>`ZNQG` `0xf75f1abc3aaad8ef90ecdd5437981472510d6dd0`<br>`UUG` `0xe4a2be9c3be38ef558c674e27213c61d41bba505` | 0.2787 | 0.0590 | 0.213/0.175/0.612 | 0.329/0.344/0.327 | 0.351/0.342/0.307 | 0.313/0.335/0.352 | 0.302/0.259/0.439 | reserve |

Selected registry mapping:

- `seen_synthetic_a` → `generated_02`: PLCD, ABGC, KPY
- `seen_synthetic_b` → `generated_04`: EVVY, RXVK, ZTZ
- `replicate_heldout_synthetic_a` → `generated_06`: ACLF, UHLV, KHJ
- `replicate_heldout_synthetic_b` → `generated_11`: PUVR, LPST, AXX
- `replicate_heldout_synthetic_c` → `generated_19`: EYFJ, DGAX, KDS

## Semantic seed 9012

| Rank | Triple | Candidate names and addresses | Worst | Mean | Falcon | Granite | Mistral | OLMo-2 | Qwen3 | Role |
|---:|---|---|---:|---:|---|---|---|---|---|---|
| 1 | `generated_08` | `VKSC` `0xa1782789b345adc85660a421c7feed0bb51c40c7`<br>`MWQC` `0x36bdab184a8621fb25f0342cabc1d335f7e6ec32`<br>`KWR` `0xf38b715ead88607e94fc10091e7e5d1bf1caf59b` | 0.0429 | 0.0118 | 0.304/0.336/0.359 | 0.332/0.335/0.333 | 0.327/0.338/0.335 | 0.342/0.328/0.330 | 0.321/0.303/0.376 | seen_synthetic_a |
| 2 | `generated_14` | `RNCQ` `0x0fa866c91ca52569c4061a2a28ea139f4097d005`<br>`EPHA` `0x0b10b80d865e80fc70298d18d3eb91f5446637e6`<br>`BFN` `0xebb6437452329f0ae56c10720b3b5bf816c13c1b` | 0.0481 | 0.0190 | 0.306/0.330/0.365 | 0.313/0.354/0.332 | 0.356/0.320/0.324 | 0.321/0.327/0.352 | 0.285/0.344/0.371 | seen_synthetic_b |
| 3 | `generated_05` | `AEDV` `0xf79fdb6afab64461079ac7086609891434866792`<br>`YMYW` `0xa4a72b674fcc44a873735baf39b88723ac2eb8ea`<br>`JRT` `0xf230083c62c26ab50822b8355e4fb80a8e488c7c` | 0.0584 | 0.0245 | 0.304/0.318/0.378 | 0.362/0.309/0.329 | 0.350/0.323/0.327 | 0.326/0.305/0.369 | 0.348/0.275/0.377 | replicate_heldout_synthetic_a |
| 4 | `generated_01` | `MZWU` `0xbea5e7cbb933a62184be13562f924f19bb97d434`<br>`BTBX` `0x533965167660d67a1e84d460a510d65307edbebc`<br>`ZQM` `0x8e557411a3825d45b33528ce0574f64a3c08eba0` | 0.0715 | 0.0242 | 0.317/0.297/0.386 | 0.331/0.317/0.352 | 0.353/0.333/0.314 | 0.315/0.340/0.345 | 0.272/0.323/0.405 | replicate_heldout_synthetic_b |
| 5 | `generated_09` | `LUQV` `0xe98222864e99b97df7d9746bd90906e374ce9892`<br>`YPCR` `0x8a8a58f2551d58da13b3f0bd749c693444d5f72b`<br>`GXH` `0xe656d5dd568d4a2adcb2c6d929fb3c4f633915d9` | 0.0800 | 0.0209 | 0.293/0.293/0.413 | 0.333/0.326/0.341 | 0.347/0.330/0.323 | 0.328/0.321/0.351 | 0.364/0.341/0.295 | replicate_heldout_synthetic_c |
| 6 | `generated_11` | `ABMZ` `0xdcee99abc8c7d8cf1a42716a56d6952d888032ea`<br>`HVTB` `0x3f54e73465c6091a222d650c7a3a20cc81cfd830`<br>`FBH` `0xcc26416afafd7aedd3b4140545edf37ed12acf04` | 0.0817 | 0.0253 | 0.410/0.252/0.338 | 0.330/0.352/0.318 | 0.362/0.327/0.311 | 0.323/0.321/0.355 | 0.341/0.295/0.364 | reserve |
| 7 | `generated_02` | `QSWA` `0x294e2f4237af11e46a13900593123b7569343ec3`<br>`FNLY` `0xb74ebbf2d12465feeee234defd75f321f9777e4d`<br>`PFN` `0xd95dab7367056825cfa6bacbf0f5f5a19a6d9b2a` | 0.1208 | 0.0320 | 0.276/0.269/0.454 | 0.278/0.390/0.332 | 0.355/0.331/0.313 | 0.328/0.343/0.329 | 0.303/0.338/0.359 | reserve |
| 8 | `generated_17` | `WRFY` `0x9423a1f8cea8480ba8eb6e59906b7695cfb056bc`<br>`JJQN` `0x5c71c2cc6584ad8c75b3315c6ee083fbdaf07a46`<br>`RNJ` `0x9734af4fba4552585d8ab1bf56efe2ddc1735092` | 0.1369 | 0.0374 | 0.230/0.300/0.470 | 0.313/0.302/0.384 | 0.336/0.339/0.324 | 0.328/0.332/0.340 | 0.381/0.256/0.363 | reserve |
| 9 | `generated_04` | `BDEA` `0x5c17d0f5f08e7f3d8522e0f5d0b85d6039271000`<br>`MLJN` `0xb7f6bd719460b089cbe56c2d1094d2a734d2d6eb`<br>`SUW` `0xd77c97f3e5cf811df5641ad891405217ed998682` | 0.1818 | 0.0486 | 0.226/0.259/0.515 | 0.357/0.317/0.326 | 0.324/0.362/0.314 | 0.349/0.321/0.331 | 0.254/0.298/0.448 | reserve |
| 10 | `generated_10` | `PNHE` `0x9262058e1fedb719d623aba3ed7d29ed49917b18`<br>`WMMG` `0x55febfa682fdda89d124bda4714d8d3809312782`<br>`EUZ` `0x6a301a87171aa86ff61f32370c87a52a12801ae9` | 0.1822 | 0.0450 | 0.261/0.223/0.516 | 0.372/0.344/0.284 | 0.313/0.364/0.323 | 0.330/0.317/0.353 | 0.277/0.364/0.359 | reserve |
| 11 | `generated_06` | `JDHC` `0xcf38b25eda4a4c549a8acfedb8a5602aa2845b57`<br>`LYPD` `0xb4f28fae70eb3e2f6c8cbf994be46a8e79b173f7`<br>`FKT` `0xc986da81f639848bb9857261f1a3c34192d3d1d1` | 0.1857 | 0.0523 | 0.180/0.301/0.519 | 0.326/0.283/0.391 | 0.329/0.324/0.347 | 0.327/0.310/0.363 | 0.228/0.336/0.436 | reserve |
| 12 | `generated_12` | `QJGQ` `0x63d2a3a5b3d202df1d2d96116f15df128fabab67`<br>`VMRP` `0x10132a2a399a4c30a04f012a231c7a66814394db`<br>`QLJ` `0xe18531205773554b3f91bcf227b6cc28cc006528` | 0.1945 | 0.0514 | 0.172/0.301/0.528 | 0.277/0.284/0.439 | 0.341/0.341/0.318 | 0.323/0.359/0.317 | 0.289/0.354/0.357 | reserve |
| 13 | `generated_13` | `PENV` `0x8e499bfe61a4b30efbd72f24d6f6337044fe42fb`<br>`DKWU` `0xcdb7ccba683ea5f2fcadfe342a555f5278ae36eb`<br>`XVD` `0x6f953c23286c8fe48b75ae71c966f5c7fb06c9c8` | 0.2027 | 0.0545 | 0.286/0.178/0.536 | 0.395/0.263/0.342 | 0.338/0.333/0.329 | 0.343/0.331/0.326 | 0.384/0.212/0.404 | reserve |
| 14 | `generated_20` | `PVLN` `0xca61f9ba3234c1922b7ad8ec656686952d5d184e`<br>`YSUP` `0xbb93887f457864502dc3875967551c83a791ab4a`<br>`UAW` `0xc81c1d67b12a5642faacb263b47cdb9bbcc68c42` | 0.2198 | 0.0480 | 0.291/0.156/0.553 | 0.362/0.318/0.320 | 0.352/0.328/0.320 | 0.358/0.310/0.332 | 0.298/0.402/0.300 | reserve |
| 15 | `generated_18` | `NBJM` `0x004fa1e53a66c8d151c240005bb63e6fed146366`<br>`STBT` `0xbfafe5899ae83c81f99f7b8f3b016c6cd296b499`<br>`PVT` `0x92d430cf08db169f696eba6b7c7710c24f234196` | 0.2296 | 0.0753 | 0.172/0.266/0.563 | 0.226/0.399/0.375 | 0.329/0.335/0.336 | 0.310/0.369/0.322 | 0.145/0.380/0.475 | reserve |
| 16 | `generated_19` | `NMSG` `0xef8a647423daa85865a4319b7410c9ca5238525d`<br>`FVPN` `0x608b88a8429ecfedf4179c05ca783e3bb54c9b97`<br>`ZPF` `0x012cdf6b02e192242ec38d5e96e4615e03be8b3e` | 0.2604 | 0.0563 | 0.235/0.171/0.594 | 0.327/0.306/0.367 | 0.324/0.344/0.331 | 0.347/0.282/0.371 | 0.268/0.382/0.350 | reserve |
| 17 | `generated_15` | `KFDM` `0xd50e989ebe012c7ecc34eb729876a978f5d18475`<br>`RBWH` `0x2e8126bed9eb99a089701e221adf81459cb57f50`<br>`PDB` `0xb6b77c72346384baf428480dbc93ef43565d9fc7` | 0.2758 | 0.0675 | 0.131/0.259/0.609 | 0.279/0.293/0.429 | 0.334/0.333/0.333 | 0.317/0.326/0.356 | 0.269/0.286/0.445 | reserve |
| 18 | `generated_16` | `REQJ` `0xb9050f1a5f78bfbaa49d205385618941ee7824ec`<br>`ZLZW` `0x7bd0ee7dd60a12034eb919f712701c84ca814449`<br>`ZJL` `0x853b5fdb72fb8f3ed03ecc3adf3a83edb6946bd5` | 0.2773 | 0.0495 | 0.174/0.611/0.215 | 0.319/0.336/0.345 | 0.313/0.347/0.341 | 0.328/0.329/0.343 | 0.311/0.307/0.382 | reserve |
| 19 | `generated_03` | `HJYT` `0xe0346677fbd96a998fc057f8625248bee7c2f1e2`<br>`JBQS` `0xb3cb3ec88401676282b19ebeb648181616b63af3`<br>`URU` `0xd5b21278c2f1d7e1fcee76db6a94e868d0adf51d` | 0.2997 | 0.0785 | 0.148/0.219/0.633 | 0.250/0.288/0.461 | 0.346/0.327/0.327 | 0.306/0.317/0.378 | 0.265/0.297/0.438 | reserve |
| 20 | `generated_07` | `JRLF` `0x1b963541ecf1febd670b452dded346bc5260fb5b`<br>`ZMDR` `0xc0dfd25f988e91ec5bc28fdc9ce9b9710c4ce046`<br>`LAQ` `0x16e09b7cb6a3379e30b004554279e01170fe0cec` | 0.3424 | 0.0657 | 0.174/0.150/0.676 | 0.286/0.341/0.372 | 0.341/0.335/0.324 | 0.319/0.325/0.355 | 0.276/0.318/0.406 | reserve |

Selected registry mapping:

- `seen_synthetic_a` → `generated_08`: VKSC, MWQC, KWR
- `seen_synthetic_b` → `generated_14`: RNCQ, EPHA, BFN
- `replicate_heldout_synthetic_a` → `generated_05`: AEDV, YMYW, JRT
- `replicate_heldout_synthetic_b` → `generated_01`: MZWU, BTBX, ZQM
- `replicate_heldout_synthetic_c` → `generated_09`: LUQV, YPCR, GXH

