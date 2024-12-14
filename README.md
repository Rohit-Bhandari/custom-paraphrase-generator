# Custom Paraphrase Generator

Paraphrase Generation is the process of presenting and conveying information of original sentence/ phrase in alternative words and order. Paraphrasing text can facilitate reading comprehension by transforming the text into a more familiar, and in the field of composition, allow writers to restate ideas from other works or their own drafts so that the reformatted language may better suit a voice, flow, or line of argument.

## Conclusion

1. Successfully built a Custom Paraphrase Generator using the T5 model fine-tuned on the paraphrase dataset (humarin/chatgpt_paraphraser_on_T5_base) and compared its performance with a larger LLM (Phi3-1.5B).
2. Measured system efficiency by calculating end-to-end latency and throughput in terms of tokens per second.
3. Evaluated the generated paraphrases using BLEU and ROUGE scores for quality assessment.
As a future improvement, the pipeline can be enhanced by:
    * Fine-tuning the model on a subset of domain-specific datasets from the target environment.
    * Refining the prompt engineering process to optimize the model's paraphrasing quality.