//! Tests of the shared building blocks against plain MLX reference computations.

use std::collections::HashMap;

use mlx_rs::{
    Array, Dtype,
    ops::{self, QuantizeOptions, indexing::IndexOp},
    random,
};
use serde_json::json;

use super::cache::KvCache;
use super::kernels::GatedDeltaKernel;
use super::layers::{Embedding, Linear, RmsNorm, SwitchLinear};
use super::weights::{QuantConfig, QuantParams, WeightStore};

/// Random normal array of `shape` from `seed`.
pub fn randn(shape: &[i32], seed: u64) -> Array {
    let key = random::key(seed).unwrap();
    random::normal::<f32>(shape, None, None, &key).unwrap()
}

/// Largest absolute difference between `a` and `b`.
pub fn max_diff(a: &Array, b: &Array) -> f32 {
    a.as_dtype(Dtype::Float32)
        .unwrap()
        .subtract(b.as_dtype(Dtype::Float32).unwrap())
        .unwrap()
        .abs()
        .unwrap()
        .max(None)
        .unwrap()
        .item_exact::<f32>()
}

/// Quantizes `w` and returns the packed weight, scales and biases.
pub fn quantize(w: &Array, bits: i32, group_size: i32) -> (Array, Array, Array) {
    let (q, s, b) = ops::quantize(
        w,
        QuantizeOptions {
            bits: Some(bits),
            group_size: Some(group_size),
            ..Default::default()
        },
    )
    .unwrap();
    (q, s, b.unwrap())
}

#[test]
fn quant_config_reads_default_and_overrides() {
    let cfg = QuantConfig::from_config(&json!({
        "quantization": {
            "group_size": 64, "bits": 4, "mode": "affine",
            "a.b": {"bits": 8, "group_size": 32, "mode": "affine"},
            "a.c": false,
        }
    }))
    .unwrap();
    assert_eq!(
        cfg.params("x.y"),
        Some(QuantParams {
            bits: 4,
            group_size: 64
        })
    );
    assert_eq!(
        cfg.params("a.b"),
        Some(QuantParams {
            bits: 8,
            group_size: 32
        })
    );
    assert_eq!(cfg.params("a.c"), None);
    assert_eq!(
        QuantConfig::from_config(&json!({})).unwrap().params("x"),
        None
    );
}

#[test]
fn quant_config_rejects_other_modes() {
    let err = QuantConfig::from_config(&json!({
        "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    }));
    assert!(err.is_err());
}

#[test]
fn quantized_linear_matches_dequantized_matmul() {
    let w = randn(&[48, 128], 1);
    let x = randn(&[2, 3, 128], 2);
    let (q, s, b) = quantize(&w, 4, 32);
    let reference = ops::matmul(
        &x,
        ops::dequantize(
            &q,
            &s,
            &b,
            ops::DequantizeOptions {
                bits: Some(4),
                group_size: Some(32),
                ..Default::default()
            },
        )
        .unwrap()
        .t(),
    )
    .unwrap();
    let mut tensors = HashMap::new();
    tensors.insert("l.weight".to_owned(), q);
    tensors.insert("l.scales".to_owned(), s);
    tensors.insert("l.biases".to_owned(), b);
    let quant = QuantConfig::from_config(&json!({
        "quantization": {"group_size": 64, "bits": 8, "l": {"bits": 4, "group_size": 32}}
    }))
    .unwrap();
    let mut store = WeightStore::from_tensors(tensors, quant);
    let lin = Linear::load(&mut store, "l").unwrap();
    assert!(store.remaining().is_empty());
    let out = lin.forward(&x).unwrap();
    assert_eq!(out.shape(), &[2, 3, 48]);
    assert!(max_diff(&out, &reference) < 1e-3);
}

#[test]
fn dense_linear_is_x_w_transposed() {
    let w = randn(&[5, 7], 3);
    let x = randn(&[1, 2, 7], 4);
    let mut store = WeightStore::from_tensors(
        HashMap::from([("d.weight".into(), w.clone())]),
        QuantConfig::default(),
    );
    let lin = Linear::load(&mut store, "d").unwrap();
    let reference = ops::matmul(&x, w.t()).unwrap();
    assert!(max_diff(&lin.forward(&x).unwrap(), &reference) < 1e-5);
}

#[test]
fn quantized_embedding_reads_rows() {
    let table = randn(&[10, 64], 5);
    let (q, s, b) = quantize(&table, 8, 64);
    let mut store = WeightStore::from_tensors(
        HashMap::from([
            ("e.weight".into(), q),
            ("e.scales".into(), s),
            ("e.biases".into(), b),
        ]),
        QuantConfig::from_config(&json!({"quantization": {"bits": 8, "group_size": 64}})).unwrap(),
    );
    let emb = Embedding::load(&mut store, "e").unwrap();
    let ids = Array::from_slice(&[3u32, 7, 3], &[1, 3]);
    let out = emb.forward(&ids).unwrap();
    assert_eq!(out.shape(), &[1, 3, 64]);
    let row = table.index(7);
    assert!(max_diff(&out.index((0, 1)), &row) < 0.05);
    assert!(max_diff(&out.index((0, 0)), &out.index((0, 2))) == 0.0);
}

#[test]
fn switch_linear_sorted_and_unsorted_agree() {
    let experts = randn(&[4, 32, 64], 6);
    let (q, s, b) = quantize(&experts, 4, 32);
    let mut store = WeightStore::from_tensors(
        HashMap::from([
            ("s.weight".into(), q),
            ("s.scales".into(), s),
            ("s.biases".into(), b),
        ]),
        QuantConfig::from_config(&json!({"quantization": {"bits": 4, "group_size": 32}})).unwrap(),
    );
    let lin = SwitchLinear::load(&mut store, "s").unwrap();
    let x = randn(&[1, 3, 64], 7);
    let idx = Array::from_slice(&[2u32, 0, 1, 2, 3, 0], &[1, 3, 2]);
    let unsorted = lin
        .forward(&x.reshape(&[1, 3, 1, 1, 64]).unwrap(), &idx, false)
        .unwrap();
    assert_eq!(unsorted.shape(), &[1, 3, 2, 1, 32]);
    // Token t of expert e, computed alone.
    // (token, expert, slot of that expert in the token's routing).
    for (t, e, pos) in [(0, 2, 0), (1, 2, 1), (2, 0, 1)] {
        let single = lin
            .forward(
                &x.index((.., t..t + 1, ..))
                    .reshape(&[1, 1, 1, 1, 64])
                    .unwrap(),
                &Array::from_slice(&[e as u32], &[1, 1, 1]),
                false,
            )
            .unwrap();
        let got = unsorted.index((0, t, pos));
        assert!(
            max_diff(&got, &single.reshape(&[1, 32]).unwrap()) < 1e-4,
            "t={t} e={e}"
        );
    }
}

#[test]
fn grouped_rms_norm_normalizes_each_group() {
    let x = randn(&[1, 2, 8], 8);
    let norm = RmsNorm {
        weight: Array::from_slice(&[1.0f32; 8], &[8]),
        eps: 1e-6,
        group: Some(4),
    };
    let out = norm.forward(&x).unwrap();
    let first = mlx_rs::fast::rms_norm(x.index((.., .., ..4)), None, 1e-6).unwrap();
    let second = mlx_rs::fast::rms_norm(x.index((.., .., 4..)), None, 1e-6).unwrap();
    let reference = ops::concatenate(&[first, second], -1).unwrap();
    assert!(max_diff(&out, &reference) < 1e-5);
}

#[test]
fn kv_cache_grows_past_its_step_and_keeps_rows() {
    let mut cache = KvCache::default();
    let a = randn(&[1, 2, 200, 4], 9);
    let b = randn(&[1, 2, 100, 4], 10);
    let (k1, _) = cache.update_and_fetch(&a, &a).unwrap();
    assert_eq!(k1.shape(), &[1, 2, 200, 4]);
    let (k2, v2) = cache.update_and_fetch(&b, &b).unwrap();
    assert_eq!(cache.offset(), 300);
    assert_eq!(k2.shape(), &[1, 2, 300, 4]);
    let reference = ops::concatenate(&[&a, &b], 2).unwrap();
    assert_eq!(max_diff(&k2, &reference), 0.0);
    assert_eq!(max_diff(&v2, &reference), 0.0);
    cache.clear();
    assert_eq!(cache.offset(), 0);
}

/// The gated delta recurrence with plain MLX ops, one step at a time.
fn gated_delta_reference(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
    (hk, hv): (i32, i32),
) -> (Array, Array) {
    let t = q.dim(0);
    let rep = hv / hk;
    let expand = |x: &Array| {
        // [Hk, D] -> [Hv, D]: value head n reads key head n / rep.
        let idx: Vec<i32> = (0..hv).map(|n| n / rep).collect();
        x.take_axis(Array::from_slice(&idx, &[hv]), 0)
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap()
    };
    let mut s = state.clone();
    let mut ys = Vec::new();
    for i in 0..t {
        let (qi, ki) = (expand(&q.index(i)), expand(&k.index(i)));
        let vi = v.index(i).as_dtype(Dtype::Float32).unwrap();
        let gi = g.index(i).reshape(&[hv, 1, 1]).unwrap();
        let bi = beta.index(i).reshape(&[hv, 1]).unwrap();
        s = s.multiply(&gi).unwrap();
        // S: [Hv, Dv, Dk]; S k -> [Hv, Dv].
        let kv = ops::matmul(&s, ki.reshape(&[hv, -1, 1]).unwrap())
            .unwrap()
            .squeeze_axes(&[-1])
            .unwrap();
        let delta = vi.subtract(&kv).unwrap().multiply(&bi).unwrap();
        s = s
            .add(
                delta
                    .reshape(&[hv, -1, 1])
                    .unwrap()
                    .multiply(ki.reshape(&[hv, 1, -1]).unwrap())
                    .unwrap(),
            )
            .unwrap();
        ys.push(
            ops::matmul(&s, qi.reshape(&[hv, -1, 1]).unwrap())
                .unwrap()
                .squeeze_axes(&[-1])
                .unwrap(),
        );
    }
    (ops::stack(&ys, 0).unwrap(), s)
}

#[test]
fn gated_delta_kernel_matches_reference() {
    let (hk, hv, dk, dv, t) = (2, 4, 32, 16, 5);
    let kernel = GatedDeltaKernel::new(hk, hv, dk, dv, Dtype::Float32).unwrap();
    let q = randn(&[t, hk, dk], 11)
        .multiply(Array::from_f32(0.2))
        .unwrap();
    let k = randn(&[t, hk, dk], 12)
        .multiply(Array::from_f32(0.2))
        .unwrap();
    let v = randn(&[t, hv, dv], 13);
    let g = random::uniform::<f32, f32>(0.5, 1.0, &[t, hv], &random::key(14).unwrap()).unwrap();
    let beta = random::uniform::<f32, f32>(0.0, 1.0, &[t, hv], &random::key(15).unwrap()).unwrap();
    let state = randn(&[hv, dv, dk], 16)
        .multiply(Array::from_f32(0.1))
        .unwrap();
    let (y, s) = kernel.apply(&q, &k, &v, &g, &beta, &state).unwrap();
    let (y_ref, s_ref) = gated_delta_reference(&q, &k, &v, &g, &beta, &state, (hk, hv));
    assert!(
        max_diff(&y, &y_ref) < 1e-4,
        "y differs by {}",
        max_diff(&y, &y_ref)
    );
    assert!(
        max_diff(&s, &s_ref) < 1e-4,
        "state differs by {}",
        max_diff(&s, &s_ref)
    );

    // Two calls carrying the state equal one call over all steps.
    let (y1, s1) = kernel
        .apply(
            &q.index(..2),
            &k.index(..2),
            &v.index(..2),
            &g.index(..2),
            &beta.index(..2),
            &state,
        )
        .unwrap();
    let (y2, s2) = kernel
        .apply(
            &q.index(2..),
            &k.index(2..),
            &v.index(2..),
            &g.index(2..),
            &beta.index(2..),
            &s1,
        )
        .unwrap();
    assert!(max_diff(&ops::concatenate(&[y1, y2], 0).unwrap(), &y) < 1e-5);
    assert!(max_diff(&s2, &s) < 1e-5);
}

#[test]
fn gated_delta_kernel_rejects_bad_shapes() {
    assert!(GatedDeltaKernel::new(3, 4, 32, 16, Dtype::Float32).is_err());
    assert!(GatedDeltaKernel::new(2, 4, 30, 16, Dtype::Float32).is_err());
}
