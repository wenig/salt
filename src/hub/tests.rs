//! Tests of download supervision.

use std::time::Duration;

use hf_hub::api::tokio::Progress;

use super::{Received, wanted, watch};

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

#[test]
fn only_model_files_are_fetched() {
    assert!(wanted("model-00001-of-00007.safetensors"));
    assert!(wanted("tiktoken.model"));
    assert!(!wanted("README.md"));
    assert!(!wanted("encoding_qwen4.py"));
}
