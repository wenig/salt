//! Tests of download supervision and the cache check.

use std::path::PathBuf;
use std::time::Duration;

use hf_hub::api::tokio::Progress;

use super::{Received, complete, wanted, watch};

/// Stall limit of these tests.
const STALL: Duration = Duration::from_millis(300);

#[tokio::test]
async fn a_silent_transfer_is_given_up() {
    let received = Received::default();
    let never = std::future::pending::<()>();
    assert!(watch(never, &received, STALL, "f").await.is_none());
}

#[tokio::test]
async fn a_slow_transfer_with_data_is_not() {
    let received = Received::default();
    let mut progress = received.clone();
    let slow = async move {
        for _ in 0..10 {
            tokio::time::sleep(STALL / 5).await;
            progress.update(1).await;
        }
        "done"
    };
    assert_eq!(watch(slow, &received, STALL, "f").await, Some("done"));
}

/// A fresh directory holding `files`, each with `index` as the content of the index.
fn snapshot(files: &[&str], index: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("salt-hub-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    for file in files {
        let content = if *file == "model.safetensors.index.json" {
            index
        } else {
            ""
        };
        std::fs::write(dir.join(file), content).unwrap();
    }
    dir
}

/// Index of a model in two shards.
const INDEX: &str = r#"{"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors", "c": "model-1.safetensors"}}"#;

/// A snapshot is complete with its config, every shard of its index, and a tokenizer.
#[test]
fn a_snapshot_is_complete_with_all_its_files() {
    let full = [
        "config.json",
        "model.safetensors.index.json",
        "model-1.safetensors",
        "model-2.safetensors",
        "tokenizer_config.json",
        "tiktoken.model",
    ];
    let dir = snapshot(&full, INDEX);
    assert!(complete(&dir));
    std::fs::remove_dir_all(dir).unwrap();

    // Without any one of them, it is not.
    for missing in full {
        let files: Vec<_> = full.into_iter().filter(|f| *f != missing).collect();
        let dir = snapshot(&files, INDEX);
        assert!(!complete(&dir), "complete without {missing}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// A model in one file needs no index; an index that names no shards is not trusted.
#[test]
fn a_single_file_model_needs_no_index() {
    let dir = snapshot(
        &[
            "config.json",
            "model.safetensors",
            "tokenizer_config.json",
            "tokenizer.json",
        ],
        "",
    );
    assert!(complete(&dir));
    std::fs::remove_dir_all(dir).unwrap();

    let dir = snapshot(
        &[
            "config.json",
            "model.safetensors.index.json",
            "tokenizer_config.json",
            "tokenizer.json",
        ],
        r#"{"weight_map": {}}"#,
    );
    assert!(!complete(&dir));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn only_model_files_are_fetched() {
    assert!(wanted("model-00001-of-00007.safetensors"));
    assert!(wanted("tiktoken.model"));
    assert!(!wanted("README.md"));
    assert!(!wanted("encoding_qwen4.py"));
}
