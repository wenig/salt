//! Tests of the server's way to stop with the app that started it.

use std::io::{Write, pipe};
use std::time::Duration;

use super::closed;

/// The server goes on while the app holds the pipe and stops when it is gone.
#[tokio::test]
async fn the_end_of_the_input_is_noticed() {
    let (reader, mut writer) = pipe().unwrap();
    let mut closed = closed(reader).unwrap();
    writer.write_all(b"ignored").unwrap();
    let early = tokio::time::timeout(Duration::from_millis(100), &mut closed).await;
    assert!(early.is_err());

    drop(writer);
    let end = tokio::time::timeout(Duration::from_secs(5), closed).await;
    assert!(matches!(end, Ok(Ok(()))));
}
