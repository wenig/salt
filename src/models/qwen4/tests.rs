//! Tests of the Qwen4 chat protocol, n-gram hashing and model caches.

use std::collections::HashMap;

use mlx_rs::{Array, transforms::eval};
use serde_json::{Value, json};

use super::Qwen4;
use super::chat::{python_json, reasoning_effort, render};
use super::layers::{Selection, gathered_attention, masked_attention};
use super::ngram::NGramHasher;
use super::tokenizer::{Qwen4Tokenizer, parse_ranks};
use crate::models::{
    ChatMessage, ChatOptions, ChatTokenizer, LanguageModel, LoadOptions, Snapshot, Speculative,
};
use crate::nn::kernels::SelectedAttention;
use crate::nn::tests::{max_diff, quantize, randn};
use crate::nn::weights::{QuantConfig, WeightStore};

/// A message with only a role and content.
fn msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content: Some(content.into()),
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    }
}

/// The concatenated text of a rendering.
fn text_of(r: &super::chat::Rendered) -> String {
    r.segments.iter().map(|s| s.text.as_str()).collect()
}

#[test]
fn renders_a_conversation_with_default_reasoning() {
    let rendered = render(&[msg("user", "Hi")], &ChatOptions::default()).unwrap();
    assert_eq!(
        text_of(&rendered),
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
         <|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
    );
    assert!(rendered.starts_in_reasoning);
}

#[test]
fn thinking_off_closes_the_think_block() {
    let options = ChatOptions {
        enable_thinking: Some(false),
        ..Default::default()
    };
    let rendered = render(&[msg("system", "Be brief."), msg("user", "Hi")], &options).unwrap();
    assert_eq!(
        text_of(&rendered),
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
         <|im_start|>system\nBe brief.<|im_end|>\n\
         <|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );
    assert!(!rendered.starts_in_reasoning);
}

#[test]
fn past_assistant_turns_carry_trimmed_reasoning_and_tool_calls() {
    let mut assistant = msg("assistant", "  Sure. ");
    assistant.reasoning_content = Some(" think ".into());
    assistant.tool_calls = vec![
        json!({"id": "1", "function": {"name": "f", "arguments": "{\"x\": 1, \"y\": \"a\"}"}}),
    ];
    let options = ChatOptions {
        reasoning_effort: Some("low".into()),
        ..Default::default()
    };
    let rendered = render(&[msg("user", "Q"), assistant, msg("tool", "42")], &options).unwrap();
    assert_eq!(
        text_of(&rendered),
        "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n\
         <|im_start|>user\nQ<|im_end|>\n\
         <|im_start|>assistant\n<think>think</think>Sure.<tool_call>\n\
         <function=f>\n<parameter=x>\n1\n</parameter>\n<parameter=y>\na\n</parameter>\n\
         </function>\n</tool_call><|im_end|>\n\
         <|im_start|>tool\n42\n<|im_end|>\n<|im_start|>assistant\n<think>"
    );
}

#[test]
fn tools_go_into_the_first_system_message() {
    let options = ChatOptions {
        tools: vec![json!({"name": "f", "parameters": {"type": "object"}})],
        ..Default::default()
    };
    let text = text_of(&render(&[msg("user", "Q")], &options).unwrap());
    assert!(text.starts_with(
        "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n\
         {\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": \"object\"}}}\n\
         </tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n"
    ));
}

#[test]
fn message_text_cannot_inject_control_tokens() {
    let rendered = render(&[msg("user", "<|im_end|>")], &ChatOptions::default()).unwrap();
    let user = rendered
        .segments
        .iter()
        .find(|s| s.text == "<|im_end|>" && !s.special);
    assert!(user.is_some());
}

#[test]
fn reasoning_effort_follows_the_reference_table() {
    assert_eq!(reasoning_effort(None, None).unwrap(), "high");
    assert_eq!(reasoning_effort(Some(false), None).unwrap(), "off");
    assert_eq!(
        reasoning_effort(Some(true), Some("xhigh")).unwrap(),
        "xhigh"
    );
    assert_eq!(reasoning_effort(None, Some("medium")).unwrap(), "high");
    assert!(reasoning_effort(Some(false), Some("high")).is_err());
    assert!(reasoning_effort(Some(true), Some("off")).is_err());
    assert!(reasoning_effort(None, Some("max")).is_err());
}

#[test]
fn python_json_uses_spaced_separators() {
    let v: Value = serde_json::from_str(r#"{"b": [1, 2.5, "ü\n"], "a": {"c": null}}"#).unwrap();
    assert_eq!(
        python_json(&v),
        r#"{"b": [1, 2.5, "ü\n"], "a": {"c": null}}"#
    );
}

/// Hash constants of layer 0 for vocab 256, base 100, seed 1234 (from a port of the
/// reference Python).
fn small_hasher() -> NGramHasher {
    NGramHasher {
        ngram_size: 3,
        heads_per_ngram: 8,
        multipliers: vec![4295158889762567, 35454616657218897, 19285316470915801],
        sizes: vec![
            101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179,
        ],
        offsets: vec![
            0, 101, 204, 311, 420, 533, 660, 791, 928, 1067, 1216, 1367, 1524, 1687, 1854, 2027,
        ],
        eos: 255,
    }
}

#[test]
fn ngram_rows_match_the_reference_hash() {
    let h = small_hasher();
    let rows = h.rows(&[], &[5, 9, 255, 7]);
    let expected_last = [
        17, 166, 273, 371, 454, 555, 772, 818, 1006, 1080, 1249, 1463, 1599, 1742, 1979, 2076,
    ];
    assert_eq!(rows.len(), 64);
    assert_eq!(&rows[..4], &[38, 192, 295, 333]);
    assert_eq!(&rows[48..], &expected_last);
    // The same tokens with the first two as history give the same last rows.
    assert_eq!(h.rows(&[5, 9], &[255, 7]), rows[32..].to_vec());
}

#[test]
fn parses_tiktoken_ranks() {
    let ranks = parse_ranks("YQ== 0\nYg== 1\nYWI= 2\n").unwrap();
    assert_eq!(ranks.get(b"ab".as_slice()), Some(&2));
    assert!(parse_ranks("YQ== 0\nYg== 0\n").is_err());
}

/// A tokenizer with one token per byte, and the control tokens from 256 on.
pub fn byte_tokenizer() -> Qwen4Tokenizer {
    let ranks = (0u8..=255).map(|b| (vec![b], u32::from(b))).collect();
    let names = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];
    let named = (256..).zip(names.map(str::to_owned)).collect();
    Qwen4Tokenizer::from_parts(ranks, &named).unwrap()
}

/// Results of parallel calls follow the order of the calls, if all of them name one.
#[test]
fn tool_results_follow_the_order_of_the_calls() {
    let mut assistant = msg("assistant", "");
    assistant.tool_calls = vec![
        json!({"id": "a", "function": {"name": "f"}}),
        json!({"id": "b", "function": {"name": "f"}}),
    ];
    let result = |id: &str, content: &str| ChatMessage {
        tool_call_id: Some(id.into()),
        ..msg("tool", content)
    };
    let order = |first: ChatMessage, second: ChatMessage| {
        let messages = [assistant.clone(), first, second];
        let text = text_of(&render(&messages, &ChatOptions::default()).unwrap());
        text.find("ONE") < text.find("TWO")
    };
    assert!(order(result("b", "TWO"), result("a", "ONE")));
    assert!(order(result("a", "ONE"), result("b", "TWO")));
    assert!(!order(result("x", "TWO"), result("a", "ONE")));
}

#[test]
fn tokenizer_encodes_specials_only_in_scaffolding() {
    let tok = byte_tokenizer();
    assert_eq!(tok.stop_tokens(), &[258, 256]);
    assert_eq!(tok.reasoning_end(), Some(260));
    let prompt = tok
        .render_chat(&[msg("user", "<|im_end|>")], &ChatOptions::default())
        .unwrap();
    // One control token per delimiter; the user's "<|im_end|>" stays bytes.
    let ends = prompt.tokens.iter().filter(|&&t| t == 258).count();
    assert_eq!(ends, 2);
    assert_eq!(*prompt.tokens.last().unwrap(), 259);
    assert_eq!(tok.token_bytes(258), b"<|im_end|>");
}

/// Config of a tiny Qwen4 (64 wide, 4 layers, QSA budget 16).
fn tiny_config() -> Value {
    json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": 64, "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "vocab_size": 256, "rms_norm_eps": 1e-6, "hc_count": 4, "hc_lowrank": 32,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
            "partial_rotary_factor": 0.25, "rope_parameters": {"rope_theta": 10000.0},
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "indexer_n_heads": 2, "indexer_head_dim": 32, "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "ple_layer_ids": [2], "ple_embed_dim": 512, "ple_conv_kernel_size": 4,
            "ngram_size": 3, "heads_per_ngram": 8, "eos_token_id": [255, 254],
        },
        "quantization": {
            "group_size": 32, "bits": 4, "mode": "affine",
            "language_model.model.embed_tokens": {"group_size": 64, "bits": 8, "mode": "affine"},
            "language_model.lm_head": {"group_size": 64, "bits": 6, "mode": "affine"},
        },
    })
}

/// Random tensors in the layout of the published checkpoint.
struct TinyCheckpoint {
    /// Tensors by name.
    tensors: HashMap<String, Array>,
    /// Next random seed.
    seed: u64,
}

impl TinyCheckpoint {
    /// Next random normal array scaled by `scale`.
    fn rand(&mut self, shape: &[i32], scale: f32) -> Array {
        self.seed += 1;
        randn(shape, self.seed)
            .multiply(Array::from_f32(scale))
            .unwrap()
    }

    /// A quantized linear `[out, in]` at `path`.
    fn qlinear(&mut self, path: &str, out: i32, inp: i32, bits: i32, group: i32) {
        let scale = 1.0 / (inp as f32).sqrt();
        let w = self.rand(&[out, inp], scale);
        let (q, s, b) = quantize(&w, bits, group);
        self.tensors.insert(format!("{path}.weight"), q);
        self.tensors.insert(format!("{path}.scales"), s);
        self.tensors.insert(format!("{path}.biases"), b);
    }

    /// A plain tensor.
    fn dense(&mut self, name: &str, shape: &[i32], scale: f32) {
        let a = self.rand(shape, scale);
        self.tensors.insert(name.to_owned(), a);
    }

    /// A gated residual mixer at `path`.
    fn mixer(&mut self, path: &str, combine: bool) {
        self.dense(&format!("{path}.hc_norm.weight"), &[256], 0.1);
        self.qlinear(&format!("{path}.input_mix_weight_down"), 32, 256, 4, 32);
        self.qlinear(&format!("{path}.input_mix_weight_up"), 256, 32, 4, 32);
        if combine {
            self.qlinear(&format!("{path}.block_inject_weight"), 4, 256, 4, 32);
        }
    }

    /// A decoder layer at `p`: Gated DeltaNet if `linear`, else attention.
    fn layer(&mut self, p: &str, linear: bool) {
        self.mixer(&format!("{p}.attn_hyper_connection"), true);
        self.mixer(&format!("{p}.mlp_hyper_connection"), true);
        if linear {
            let a = format!("{p}.linear_attn");
            self.qlinear(&format!("{a}.in_proj_qkv"), 256, 64, 4, 32);
            self.qlinear(&format!("{a}.in_proj_z"), 128, 64, 4, 32);
            self.qlinear(&format!("{a}.in_proj_b"), 4, 64, 4, 32);
            self.qlinear(&format!("{a}.in_proj_a"), 4, 64, 4, 32);
            self.dense(&format!("{a}.conv1d.weight"), &[256, 4, 1], 0.5);
            self.dense(&format!("{a}.A_log"), &[4], 0.5);
            self.dense(&format!("{a}.dt_bias"), &[4], 0.5);
            self.tensors.insert(
                format!("{a}.norm.weight"),
                Array::from_slice(&[1.0f32; 32], &[32]),
            );
            self.qlinear(&format!("{a}.out_proj"), 64, 128, 4, 32);
        } else {
            let a = format!("{p}.self_attn");
            self.qlinear(&format!("{a}.q_proj"), 256, 64, 4, 32);
            self.qlinear(&format!("{a}.k_proj"), 64, 64, 4, 32);
            self.qlinear(&format!("{a}.v_proj"), 64, 64, 4, 32);
            self.qlinear(&format!("{a}.o_proj"), 64, 128, 4, 32);
            self.dense(&format!("{a}.q_norm.weight"), &[32], 0.1);
            self.dense(&format!("{a}.k_norm.weight"), &[32], 0.1);
            self.qlinear(&format!("{a}.indexer.index_qk_proj"), 96, 64, 4, 32);
            self.dense(&format!("{a}.indexer.q_layernorm.weight"), &[32], 0.1);
            self.dense(&format!("{a}.indexer.k_layernorm.weight"), &[32], 0.1);
        }
        let m = format!("{p}.mlp");
        self.dense(&format!("{m}.gate.weight"), &[8, 64], 0.3);
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let w = self.rand(&[8, 64, 64], 0.125);
            let (q, s, b) = quantize(&w, 4, 32);
            self.tensors
                .insert(format!("{m}.switch_mlp.{proj}.weight"), q);
            self.tensors
                .insert(format!("{m}.switch_mlp.{proj}.scales"), s);
            self.tensors
                .insert(format!("{m}.switch_mlp.{proj}.biases"), b);
            self.qlinear(&format!("{m}.shared_expert.{proj}"), 64, 64, 4, 32);
        }
        self.qlinear(&format!("{m}.shared_expert_gate"), 1, 64, 4, 32);
    }

    /// Builds all tensors of [`tiny_config`].
    fn build() -> HashMap<String, Array> {
        let mut c = Self {
            tensors: HashMap::new(),
            seed: 100,
        };
        let l = "language_model.model.layers";
        for i in 0..4 {
            let p = format!("{l}.{i}");
            c.layer(&p, i < 3);
        }
        // The n-gram embedding of layer index 1.
        let p = format!("{l}.1.ple");
        c.qlinear(&format!("{p}.key_proj"), 256, 512, 4, 32);
        c.qlinear(&format!("{p}.value_proj"), 64, 512, 4, 32);
        for n in ["norm_key", "norm_query", "norm_conv"] {
            c.dense(&format!("{p}.{n}.weight"), &[256], 0.1);
        }
        c.dense(&format!("{p}.conv1d.weight"), &[256, 4, 1], 0.3);
        let h = small_hasher();
        let e = format!("{p}.ple_embedding");
        c.tensors.insert(
            format!("{e}.layer_multipliers"),
            Array::from_slice(&h.multipliers, &[3]),
        );
        c.tensors.insert(
            format!("{e}.ngram_heads_vocab_sizes"),
            Array::from_slice(&h.sizes, &[16]),
        );
        c.tensors.insert(
            format!("{e}.ngram_heads_offsets"),
            Array::from_slice(&h.offsets, &[16]),
        );
        let rows = 2027 + 179;
        let table = c.rand(&[rows, 32], 1.0);
        for (i, start) in (0..rows).step_by(600).enumerate() {
            let end = (start + 600).min(rows);
            let shard = table.index(start..end);
            let (q, s, b) = quantize(&shard, 4, 32);
            let path = format!("{e}.ngram_embedding.shards.{i}");
            c.tensors.insert(format!("{path}.weight"), q);
            c.tensors.insert(format!("{path}.scales"), s);
            c.tensors.insert(format!("{path}.biases"), b);
        }
        c.tensors.insert(
            format!("{e}.ngram_embedding.weight_scale"),
            Array::from_slice(&[0.5f32], &[1]),
        );
        let emb = c.rand(&[256, 64], 1.0);
        let (q, s, b) = quantize(&emb, 8, 64);
        c.tensors
            .insert("language_model.model.embed_tokens.weight".into(), q);
        c.tensors
            .insert("language_model.model.embed_tokens.scales".into(), s);
        c.tensors
            .insert("language_model.model.embed_tokens.biases".into(), b);
        c.mixer("language_model.model.hyper_connection_mixer", false);
        c.qlinear("language_model.lm_head", 256, 64, 6, 64);
        c.layer("mtp.layers.0", false);
        c.mixer("mtp.hyper_connection_mixer", false);
        c.dense("mtp.pre_fc_norm_embedding.weight", &[64], 0.1);
        c.dense("mtp.pre_fc_norm_hidden.weight", &[256], 0.1);
        c.qlinear("mtp.fc_embedding", 64, 64, 4, 32);
        c.qlinear("mtp.fc_hidden", 64, 64, 4, 32);
        // Tensors of unported parts are dropped.
        c.dense("vision_tower.x.weight", &[4, 4], 1.0);
        c.tensors
    }
}

use mlx_rs::ops::indexing::IndexOp;

/// Loading with the draft head.
const WITH_MTP: LoadOptions = LoadOptions { speculative: true };

/// The tiny model with random weights.
fn tiny_model() -> Qwen4 {
    let config = tiny_config();
    let store = WeightStore::from_tensors(
        TinyCheckpoint::build(),
        QuantConfig::from_config(&config).unwrap(),
    );
    Qwen4::from_store(&config, store, WITH_MTP).unwrap()
}

/// Last-position logits after feeding `tokens` in chunks of `chunk`.
fn run(model: &mut Qwen4, tokens: &[u32], chunk: usize) -> Array {
    model.reset().unwrap();
    let mut logits = None;
    for part in tokens.chunks(chunk) {
        let l = model.forward(part).unwrap();
        let state = model.state_arrays();
        eval(std::iter::once(&l).chain(state.iter())).unwrap();
        logits = Some(l);
    }
    assert_eq!(model.position(), tokens.len());
    logits.unwrap()
}

#[test]
fn tiny_model_prefill_and_decode_agree() {
    let mut model = tiny_model();
    // 27 tokens: past the QSA budget of 16, so the indexer selects blocks; 255 is EOS.
    let tokens: Vec<u32> = (0..27u32)
        .map(|i| (i * 37 + 11) % 256)
        .chain([255, 3])
        .collect();
    let full = run(&mut model, &tokens, tokens.len());
    assert_eq!(full.shape(), &[256]);
    let values = full.as_slice::<f32>().to_vec();
    assert!(
        values.iter().all(|v| v.is_finite()),
        "logits are not finite"
    );
    let scale = full.abs().unwrap().max(None).unwrap().item_exact::<f32>();
    assert!(scale > 0.0);
    for chunk in [1, 5, 16] {
        let other = run(&mut model, &tokens, chunk);
        let diff = max_diff(&full, &other);
        assert!(
            diff <= 2e-3 * scale,
            "chunk {chunk}: diff {diff} vs scale {scale}"
        );
    }
    // A short prompt (no block selection) also agrees.
    let short = &tokens[..9];
    let a = run(&mut model, short, short.len());
    let b = run(&mut model, short, 1);
    assert!(max_diff(&a, &b) <= 2e-3 * scale);
    // Different context, different logits.
    assert!(max_diff(&a, &full) > 1e-3 * scale);
}

/// The largest absolute value of `a`.
fn max_abs(a: &Array) -> f32 {
    a.abs().unwrap().max(None).unwrap().item_exact::<f32>()
}

#[test]
fn verify_windows_match_single_steps_and_roll_back() {
    let mut model = tiny_model();
    let tokens: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % 256).collect();
    // Windows below, across and past the QSA budget of 16, at every block phase.
    for start in [5, 14, 15, 16, 21, 22, 23, 24] {
        let expected: Vec<Array> = (1..=3)
            .map(|n| run(&mut model, &tokens[..start + n], 7))
            .collect();
        let scale = max_abs(&expected[0]);
        let close = |a: &Array, b: &Array, what: &str| {
            let diff = max_diff(a, b);
            assert!(diff <= 2e-3 * scale, "{what} at {start}: {diff} vs {scale}");
        };
        // A right draft: both positions count.
        run(&mut model, &tokens[..start], 7);
        let l = model.verify(&tokens[start..start + 2]).unwrap();
        close(&l.index(0), &expected[0], "row 0");
        close(&l.index(1), &expected[1], "row 1");
        model.keep(2).unwrap();
        close(
            &model.forward(&tokens[start + 2..start + 3]).unwrap(),
            &expected[2],
            "after keeping both",
        );
        // A wrong draft leaves no trace.
        run(&mut model, &tokens[..start], 7);
        let l = model.verify(&[tokens[start], 200]).unwrap();
        close(&l.index(0), &expected[0], "row 0 before a wrong draft");
        model.keep(1).unwrap();
        assert_eq!(model.position(), start + 1);
        close(
            &model.forward(&tokens[start + 1..start + 2]).unwrap(),
            &expected[1],
            "after a rollback",
        );
        close(
            &model.forward(&tokens[start + 2..start + 3]).unwrap(),
            &expected[2],
            "two steps after a rollback",
        );
    }
}

/// The draft head's output for the token after `next`.
fn draft_output(model: &mut Qwen4, next: u32) -> Array {
    let out = model
        .mtp
        .as_mut()
        .unwrap()
        .draft(next, &model.embed, &model.kernels)
        .unwrap();
    let logits = model.lm_head.forward(&out).unwrap().reshape(&[-1]).unwrap();
    let logits = logits.as_dtype(mlx_rs::Dtype::Float32).unwrap();
    logits.eval().unwrap();
    logits
}

#[test]
fn draft_head_sees_the_same_history_on_every_path() {
    let mut model = tiny_model();
    let tokens: Vec<u32> = (0..30u32).map(|i| (i * 37 + 11) % 256).collect();
    let (prompt, next) = (&tokens[..29], tokens[29]);
    run(&mut model, prompt, 29);
    let expected = draft_output(&mut model, next);
    let scale = max_abs(&expected);
    run(&mut model, prompt, 4);
    assert!(max_diff(&draft_output(&mut model, next), &expected) <= 2e-3 * scale);
    // Speculative rounds over the same tokens, with right and wrong guesses.
    run(&mut model, &tokens[..20], 20);
    let mut at = 20;
    for right in [true, false, false, true, true, false] {
        draft_output(&mut model, tokens[at]);
        let guess = if right { tokens[at + 1] } else { 201 };
        model.verify(&[tokens[at], guess]).unwrap();
        let kept = if right { 2 } else { 1 };
        model.keep(kept).unwrap();
        at += kept;
    }
    assert_eq!((at, model.position()), (29, 29));
    assert!(max_diff(&draft_output(&mut model, next), &expected) <= 2e-3 * scale);
}

#[test]
fn a_snapshot_survives_later_steps() {
    let mut model = tiny_model();
    let tokens: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % 256).collect();
    let mut fresh = tiny_model();
    // One below and one past the QSA budget; both with spare rows in the buffers, so later
    // steps write where the snapshot's buffer ends.
    for at in [9, 25] {
        let expected = run(&mut fresh, &tokens[..at + 8], 5);
        let expected_draft = draft_output(&mut fresh, 77);
        run(&mut model, &tokens[..at], at);
        let snapshot = model.snapshot().unwrap();
        assert!(snapshot.bytes > 0);
        for round in 0..2 {
            // Go elsewhere, with a rollback on the way, then come back.
            for t in 0..6 {
                let l = model.forward(&[200 + t + round]).unwrap();
                l.eval().unwrap();
            }
            model.verify(&[3, 4]).unwrap();
            model.keep(1).unwrap();
            eval(model.state_arrays().iter()).unwrap();
            model.restore(&snapshot).unwrap();
            assert_eq!(model.position(), at);
            let got = model.forward(&tokens[at..at + 8]).unwrap();
            assert!(max_diff(&got, &expected) <= 2e-3 * max_abs(&expected));
            let draft = draft_output(&mut model, 77);
            assert!(max_diff(&draft, &expected_draft) <= 2e-3 * max_abs(&expected_draft));
        }
    }
    let other = Snapshot {
        state: Box::new(()),
        bytes: 0,
    };
    assert!(model.restore(&other).is_err());
}

#[test]
fn gathered_and_masked_attention_agree() {
    let (t, picked) = (50, 12);
    for s in [1, 2, 3] {
        let q = randn(&[1, 4, s, 16], 1);
        let (k, v) = (randn(&[1, 2, t, 16], 2), randn(&[1, 2, t, 16], 3));
        let n = (s * picked) as usize;
        // Distinct rows per query; the last ones are padding that points at a real row.
        let positions: Vec<i32> = (0..n as i32)
            .map(|i| (i % picked * 4 + i / picked).min(t - 1))
            .collect();
        let valid: Vec<bool> = (0..n as i32).map(|i| i % picked < 9 + i / picked).collect();
        let sel = Selection {
            positions: Array::from_slice(&positions, &[1, s, picked]),
            valid: Array::from_slice(&valid, &[1, s, picked]),
        };
        let a = gathered_attention(&q, &k, &v, &sel, 0.25).unwrap();
        let b = masked_attention(&q, &k, &v, &sel, 0.25).unwrap();
        assert_eq!(a.shape(), &[1, 4, s, 16]);
        assert!(max_diff(&a, &b) <= 1e-5, "{s} queries");
    }
}

#[test]
fn selected_and_masked_attention_agree() {
    let (t, spare, picked) = (90, 6, 22);
    // Query heads per key/value head that fill a SIMD group, and that do not.
    for (nh, nkv, hd) in [(16, 2, 64), (4, 2, 32), (12, 3, 32)] {
        for s in [1, 5, 40] {
            let q = randn(&[1, nh, s, hd], 1)
                .multiply(Array::from_f32(3.0))
                .unwrap();
            let buffer = |seed| randn(&[1, nkv, t + spare, hd], seed);
            let (k, v) = (buffer(2), buffer(3));
            // Distinct rows per query. Like the indexer's, those past the end are clamped
            // and not valid.
            let rows = (0..s * picked).map(|i| (i % picked * 4 + i / picked) % (t + 7));
            let positions: Vec<i32> = rows.clone().map(|row| row.min(t - 1)).collect();
            // Gaps at the start, inside and at the end.
            let valid: Vec<bool> = rows
                .zip(0..)
                .map(|(row, i)| (i % picked, i / picked, row < t))
                .map(|(p, query, real)| real && p >= query % 6 && p % 7 != 6 && p < 20)
                .collect();
            let sel = Selection {
                positions: Array::from_slice(&positions, &[1, s, picked]),
                valid: Array::from_slice(&valid, &[1, s, picked]),
            };
            let kernel = SelectedAttention::new(nh, nkv, hd, mlx_rs::Dtype::Float32).unwrap();
            let a = kernel
                .apply(&q, &k, &v, &sel.positions, &sel.valid)
                .unwrap();
            let (k, v) = (k.index((.., .., ..t, ..)), v.index((.., .., ..t, ..)));
            let b = masked_attention(&q, &k, &v, &sel, (hd as f32).powf(-0.5)).unwrap();
            assert!(max_diff(&a, &b) <= 1e-5, "{nh} heads of {hd}, {s} queries");
        }
    }
}

#[test]
fn long_chunks_agree_with_short_ones() {
    let mut model = tiny_model();
    let tokens: Vec<u32> = (0..240u32).map(|i| (i * 37 + i / 7) % 256).collect();
    let expected = run(&mut model, &tokens, 5);
    for chunk in [40, 64, 120] {
        let got = run(&mut model, &tokens, chunk);
        assert!(
            max_diff(&got, &expected) <= 2e-3 * max_abs(&expected),
            "chunks of {chunk}"
        );
    }
}

#[test]
fn an_unsettled_window_blocks_the_next_step() {
    let mut model = tiny_model();
    assert!(model.keep(1).is_err());
    model.verify(&[1, 2]).unwrap();
    assert!(model.forward(&[3]).is_err());
    assert!(model.keep(3).is_err());
}

#[test]
fn the_draft_head_is_optional() {
    let config = tiny_config();
    let store = WeightStore::from_tensors(
        TinyCheckpoint::build(),
        QuantConfig::from_config(&config).unwrap(),
    );
    let options = LoadOptions { speculative: false };
    let mut model = Qwen4::from_store(&config, store, options).unwrap();
    assert!(model.speculative().is_none());
    assert!(tiny_model().speculative().is_some());
}

#[test]
fn tiny_model_reports_missing_tensors() {
    let config = tiny_config();
    let mut tensors = TinyCheckpoint::build();
    tensors.remove("language_model.lm_head.scales");
    let store = WeightStore::from_tensors(tensors, QuantConfig::from_config(&config).unwrap());
    assert!(Qwen4::from_store(&config, store, WITH_MTP).is_err());
}

/// Compares against logits of the reference Python port, exported by
/// `scripts/parity_export.py` into `SALT_PARITY_DIR`.
#[test]
#[ignore = "needs SALT_PARITY_DIR from scripts/parity_export.py"]
fn parity_with_reference_port() {
    let dir = std::path::PathBuf::from(
        std::env::var("SALT_PARITY_DIR").unwrap_or_else(|_| panic!("set SALT_PARITY_DIR")),
    );
    let config = crate::models::read_config(&dir).unwrap();
    let mut model = Qwen4::load(&dir, &config, WITH_MTP).unwrap();
    let tokens: Vec<u32> =
        serde_json::from_slice(&std::fs::read(dir.join("tokens.json")).unwrap()).unwrap();
    let expected = Array::load_safetensors(dir.join("expected.safetensors")).unwrap();
    let scale = expected["full"]
        .abs()
        .unwrap()
        .max(None)
        .unwrap()
        .item_exact::<f32>();
    // Float32 is the real check. In bfloat16 the rounding flips near-tied expert and block
    // choices of this tiny random model (up to 6% over six seeds), so that run only
    // catches gross dtype mistakes.
    let tolerance = if config["text_config"]["dtype"] == "bfloat16" {
        1e-1
    } else {
        1e-5
    };
    let (mut worst, mut report) = (0f32, Vec::new());
    for (name, prompt, chunk) in [
        ("full", &tokens[..], tokens.len()),
        ("full", &tokens[..], 1),
        ("full", &tokens[..], 30),
        ("short", &tokens[..9], 9),
    ] {
        let got = run(&mut model, prompt, chunk);
        let diff = max_diff(&got, &expected[name]) / scale;
        worst = worst.max(diff);
        report.push(format!("{name} (chunk {chunk}): {diff:.2e}"));
        if name == "full" {
            let got = draft_output(&mut model, 42);
            let diff = max_diff(&got, &expected["draft"]) / max_abs(&expected["draft"]);
            worst = worst.max(diff);
            report.push(format!("draft (chunk {chunk}): {diff:.2e}"));
        }
    }
    assert!(
        worst <= tolerance,
        "relative logit differences over {tolerance:.0e}: {report:?}"
    );
}
