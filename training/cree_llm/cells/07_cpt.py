_CPT_KEY = fingerprint(
    base=CFG.base_model, seq=CFG.seq_len, lora=CFG.lora_r,
    epochs=CFG.cpt_epochs, sentences=(PROC / "lm_train.jsonl").stat().st_size,
    clean=CLEAN_VERSION,
)

if SCORING_ONLY or stage_done("cpt", _CPT_KEY, requires=CKPT / "cpt" / "adapter_config.json"):
    cpt_history = read_metrics("CPT")
else:
    fresh_if_forced("cpt")
    cree_texts = [r["text"] for r in read_jsonl(PROC / "lm_train.jsonl")]

    from transformers import AutoTokenizer as _AutoTokenizer

    _tok = _AutoTokenizer.from_pretrained(PROC / "tokenizer")
    cree_ds = PackedCausalDataset(cree_texts, _tok, CFG.seq_len, limit=CFG.max_cpt_packs)
    log(f"CPT: {len(cree_texts)} Cree sentences -> {len(cree_ds)} packed blocks of {CFG.seq_len} tokens")

    english_blocks: list[list[int]] = []
    try:
        from datasets import load_dataset

        wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        en_texts = [t for t in wt["text"] if len(t.strip()) > 200]
        if SMOKE:
            en_texts = en_texts[:40]
        en_ds = PackedCausalDataset(en_texts, _tok, CFG.seq_len, limit=max(8, len(cree_ds) // 9))
        english_blocks = en_ds.blocks
        log(f"CPT: {len(english_blocks)} English replay blocks (10% of the stream)")
    except Exception as exc:
        log(f"CPT: English replay unavailable ({exc}); training on Cree only")

    mixed_blocks: list[list[int]] = []
    for i, block in enumerate(cree_ds.blocks):
        if english_blocks and i % 9 == 8:
            mixed_blocks.append(english_blocks[(i // 9) % len(english_blocks)])
        else:
            mixed_blocks.append(block)

    cpt_data = BlockDataset(mixed_blocks)
    del _tok

    model, tok = load_model()
    model.train()

    cpt_history = run_training(
        model, cpt_data, None, CKPT / "cpt",
        epochs=CFG.cpt_epochs, lr=CFG.cpt_lr,
        micro=CFG.micro_batch, accum=CFG.grad_accum, tag="CPT", key=_CPT_KEY,
    )
    mark_stage("cpt", _CPT_KEY, sentences=len(cree_texts), blocks=len(cpt_data))
    log(f"CPT adapter saved to {CKPT / 'cpt'}")

loss_curve(cpt_history, PLOTS / "cpt_loss.png", "Continued pretraining loss")
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
