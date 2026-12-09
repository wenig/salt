//! Tests of the port text field.

use super::clean;

/// Valid ports stay as they are.
#[test]
fn keeps_valid_ports() {
    for port in ["1", "80", "8080", "65535"] {
        assert_eq!(clean(port), port);
    }
}

/// Anything but digits is dropped, and so are leading zeros.
#[test]
fn drops_invalid_characters() {
    assert_eq!(clean("80a8 0\n"), "8080");
    assert_eq!(clean("-1"), "1");
    assert_eq!(clean("0080"), "80");
}

/// Digits that would exceed the highest port are cut off.
#[test]
fn cuts_off_too_large_ports() {
    assert_eq!(clean("65536"), "6553");
    assert_eq!(clean("80801"), "8080");
}

/// Text without a port becomes empty, which stands for the default.
#[test]
fn empties_text_without_port() {
    for text in ["", "0", "abc"] {
        assert_eq!(clean(text), "");
    }
}
