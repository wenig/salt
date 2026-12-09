//! The menu row with the text field for the server's port.

#[cfg(test)]
mod tests;

use objc2::rc::Retained;
use objc2::{MainThreadMarker, MainThreadOnly, define_class, msg_send};
use objc2_app_kit::{
    NSAccessibility, NSAutoresizingMaskOptions, NSEvent, NSTextField, NSTextFieldBezelStyle, NSView,
};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString, ns_string};

/// The port used while the field is empty; the server's own default.
pub const DEFAULT: u16 = crate::server::DEFAULT_PORT;

/// Size of the row, in points; the menu stretches it to its own width.
const ROW: NSSize = NSSize::new(220.0, 32.0);

/// Space between the row's content and its left and right edges, in points.
const MARGIN: f64 = 14.0;

/// Size of the text field, in points.
const FIELD: NSSize = NSSize::new(64.0, 22.0);

define_class!(
    // SAFETY: the one override calls `super`, and `PortField` has no `Drop`.
    /// A text field that takes the keyboard when clicked inside an open menu.
    #[unsafe(super(NSTextField))]
    #[thread_kind = MainThreadOnly]
    #[name = "SaltPortField"]
    #[derive(Debug)]
    pub struct PortField;

    /// Overrides of `NSView`.
    impl PortField {
        /// Makes the menu's window receive key presses, then handles the click as usual.
        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, event: &NSEvent) {
            if self.isEnabled()
                && let Some(window) = self.window()
            {
                window.makeKeyWindow();
            }
            // SAFETY: this is the signature of NSTextField's `mouseDown:`.
            unsafe { msg_send![super(self), mouseDown: event] }
        }
    }
);

impl PortField {
    /// Creates the field with the default port in it.
    fn new(mtm: MainThreadMarker, frame: NSRect) -> Retained<Self> {
        // SAFETY: `initWithFrame:` is NSTextField's designated initializer.
        let field: Retained<Self> = unsafe { msg_send![Self::alloc(mtm), initWithFrame: frame] };
        field.setBezeled(true);
        field.setBezelStyle(NSTextFieldBezelStyle::RoundedBezel);
        field.setPlaceholderString(Some(&NSString::from_str(&DEFAULT.to_string())));
        field.setAccessibilityLabel(Some(ns_string!("Port")));
        field.show(DEFAULT);
        field
    }

    /// Shows `port` in the field.
    pub fn show(&self, port: u16) {
        self.setStringValue(&NSString::from_str(&port.to_string()));
    }

    /// Removes what can't be part of a port from the typed text and returns the port.
    pub fn read(&self) -> u16 {
        let typed = self.stringValue().to_string();
        let cleaned = clean(&typed);
        // Setting the text moves the cursor, so only do it when something was removed.
        if cleaned != typed {
            self.setStringValue(&NSString::from_str(&cleaned));
        }
        cleaned.parse().unwrap_or(DEFAULT)
    }
}

/// Builds the row: the label "Port" on the left and the text field on the right.
pub fn row(mtm: MainThreadMarker) -> (Retained<NSView>, Retained<PortField>) {
    let row = NSView::initWithFrame(NSView::alloc(mtm), NSRect::new(NSPoint::ZERO, ROW));
    row.setAutoresizingMask(NSAutoresizingMaskOptions::ViewWidthSizable);

    let label = NSTextField::labelWithString(ns_string!("Port"), mtm);
    label.sizeToFit();
    label.setFrameOrigin(NSPoint::new(
        MARGIN,
        (ROW.height - label.frame().size.height) / 2.0,
    ));
    row.addSubview(&label);

    let origin = NSPoint::new(
        ROW.width - MARGIN - FIELD.width,
        (ROW.height - FIELD.height) / 2.0,
    );
    let field = PortField::new(mtm, NSRect::new(origin, FIELD));
    // Stay at the right edge when the menu stretches the row.
    field.setAutoresizingMask(NSAutoresizingMaskOptions::ViewMinXMargin);
    row.addSubview(&field);
    (row, field)
}

/// Reduces `text` to the start of a valid port: its digits without leading zeros, cut
/// off before they exceed 65535. Empty if no digits are left.
fn clean(text: &str) -> String {
    let mut port: u16 = 0;
    for digit in text.chars().filter_map(|c| c.to_digit(10)) {
        let Some(next) = port
            .checked_mul(10)
            .and_then(|port| port.checked_add(digit as u16))
        else {
            break;
        };
        port = next;
    }
    if port == 0 {
        String::new()
    } else {
        port.to_string()
    }
}
