# MAGI-2 on Ascend A3 · bounded FP32 intermediates in mHC post

At 28,420 local rows, the post operation needed **6.930 GB less peak allocated memory above live inputs** on an Ascend 910C. Its median synchronized time fell from **37.851 to 30.499 ms**. The measured outputs were bitwise equal. Read [the matched measurements](revision8/README.md) for the scope, raw data and limits.

| Question | Where to check |
| --- | --- |
| What does the patch change? | [Candidate be787c7f](https://github.com/YZYY95K/vllm-omni/commit/be787c7feb76b5a502dd6f97bb8d8e5548d9ad37) against [03fc5b51](https://github.com/vllm-project/vllm-omni/commit/03fc5b510e571e8d39646fd071e219aad431ffb5) |
| Are the comparisons reproducible? | [Runbook](revision8/RUN.md) · [Original plan](revision8/PLAN8.md) · [Checksums](SHA256SUMS) |
| How does the result vary with size? | [All distributions](revision8/metrics.csv) · [InferRSI records](revision8/proof/ir) · [Tails and controls](revision8/proof/tails) |
| Does it preserve output bits? | [Serialized BF16 pair](revision8/proof/tails) · [Sampler arrays](revision8/proof/step) · [RGB and PCM](revision8/proof/decode) |
| How far does the saving carry? | [Two-rank expert block](revision8/proof/moesp-74543-32768) · [Earlier topology sweep](first-study.md) |

The benefit is local to the operation. End-to-end peak memory, latency and quality with the trained 483B checkpoint remain unmeasured. At 8,191 rows the untiled control took about 7 µs longer in one series. In the two-rank expert block the allocation peak stayed flat.

The [first study](first-study.md) at `d7772b0b` has the same production and CI files. Only the regression test changed in the second commit. The two studies retain their own data, scripts, protocols and failure records. No datasets, checkpoints or user media are included. The diagnostic clips contain artificial patterns and noise. **Mute playback.**

This is a separate evidence branch. It contributes no files to the proposed upstream diff. See [LICENSE](LICENSE), [MAGI-LICENSE](MAGI-LICENSE) and [NOTICE](NOTICE). OpenAI Codex assisted with implementation, experiments and reporting.
