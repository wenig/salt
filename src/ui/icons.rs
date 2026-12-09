//! Icons of the menu bar item and its menu.

#[cfg(test)]
mod tests;

use block2::RcBlock;
use objc2::AnyThread;
use objc2::rc::Retained;
use objc2::runtime::Bool;
use objc2_app_kit::{
    NSBezierPath, NSColor, NSCompositingOperation, NSGraphicsContext, NSImage,
    NSRectFillUsingOperation,
};
use objc2_core_graphics::CGContext;
use objc2_foundation::{NSData, NSPoint, NSRect, NSSize, NSString, ns_string};

/// The app's salt shaker, as an SVG in the size of the menu bar icon.
const SALT: &[u8] = include_bytes!("assets/salt.svg");

/// Width and height of a model's logo in the menu, in points.
const LOGO_SIZE: f64 = 32.0;

/// Width and height of the play badge, as a share of the icon's shorter side.
const BADGE_SHARE: f64 = 0.33;

/// Smallest width and height of the play badge, in points, so it stays visible on the
/// menu bar icon.
const BADGE_MIN: f64 = 7.0;

/// Width of the gap between the badge and the icon, as a share of the badge's size.
const BADGE_GAP: f64 = 0.15;

/// Loads the SF Symbol `name`, tinted by macOS to match its surroundings.
///
/// `description` is what VoiceOver reads for it.
pub fn symbol(name: &NSString, description: Option<&NSString>) -> Option<Retained<NSImage>> {
    let image = NSImage::imageWithSystemSymbolName_accessibilityDescription(name, description)?;
    image.setTemplate(true);
    Some(image)
}

/// Loads the app's salt shaker for the menu bar, tinted by macOS to match its surroundings.
///
/// `description` is what VoiceOver reads for it.
pub fn salt(description: &NSString) -> Option<Retained<NSImage>> {
    let image = NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(SALT))?;
    image.setTemplate(true);
    image.setAccessibilityDescription(Some(description));
    Some(image)
}

/// Decodes a model's logo, drawn in the menu's icon color using only its shape.
pub fn logo(png: &[u8]) -> Option<Retained<NSImage>> {
    let image = NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(png))?;
    image.setSize(NSSize::new(LOGO_SIZE, LOGO_SIZE));
    image.setTemplate(true);
    Some(image)
}

/// Returns `icon` with a play badge in `color` in its lower right corner.
///
/// macOS tints template images in one color, so the result is no template: it draws
/// `icon` in the label color itself, each time for the light or dark mode in effect.
pub fn with_play_badge(
    icon: &Retained<NSImage>,
    color: Retained<NSColor>,
    description: &NSString,
) -> Option<Retained<NSImage>> {
    let play = symbol(ns_string!("play.fill"), None)?;
    let icon = icon.clone();
    let size = icon.size();

    let draw = RcBlock::new(move |bounds: NSRect| -> Bool {
        let Some(context) = NSGraphicsContext::currentContext() else {
            return Bool::NO;
        };
        let side = (bounds.size.width.min(bounds.size.height) * BADGE_SHARE).max(BADGE_MIN);
        let badge = NSRect::new(
            NSPoint::new(bounds.origin.x + bounds.size.width - side, bounds.origin.y),
            NSSize::new(side, side),
        );

        // A layer, so that the gap cuts into the icon and not into what is behind it.
        in_layer(&context, || {
            draw_tinted(&context, &icon, bounds, &NSColor::labelColor());
            context.setCompositingOperation(NSCompositingOperation::Clear);
            NSBezierPath::bezierPathWithOvalInRect(grow(badge, side * BADGE_GAP)).fill();
        });
        let play_rect = fit(play.size(), badge);
        draw_tinted(&context, &play, play_rect, &color);
        Bool::YES
    });
    let image = NSImage::imageWithSize_flipped_drawingHandler(size, false, &draw);
    image.setAccessibilityDescription(Some(description));
    Some(image)
}

/// Draws the shape of `image` into `rect`, filled with `color`.
fn draw_tinted(context: &NSGraphicsContext, image: &NSImage, rect: NSRect, color: &NSColor) {
    in_layer(context, || {
        image.drawInRect(rect);
        color.set();
        NSRectFillUsingOperation(rect, NSCompositingOperation::SourceIn);
    });
}

/// Runs `draw` on an empty layer, then puts the layer on top of what `context` holds.
fn in_layer(context: &NSGraphicsContext, draw: impl FnOnce()) {
    let cg = context.CGContext();
    context.saveGraphicsState();
    // SAFETY: the context is valid, and the auxiliary info may be null.
    unsafe { CGContext::begin_transparency_layer(Some(&cg), None) };
    draw();
    CGContext::end_transparency_layer(Some(&cg));
    context.restoreGraphicsState();
}

/// Extends `rect` by `margin` on every side.
fn grow(rect: NSRect, margin: f64) -> NSRect {
    NSRect::new(
        NSPoint::new(rect.origin.x - margin, rect.origin.y - margin),
        NSSize::new(
            rect.size.width + 2.0 * margin,
            rect.size.height + 2.0 * margin,
        ),
    )
}

/// The largest rectangle with the proportions of `size` that fits centered in `rect`.
fn fit(size: NSSize, rect: NSRect) -> NSRect {
    let scale = (rect.size.width / size.width).min(rect.size.height / size.height);
    let fitted = NSSize::new(size.width * scale, size.height * scale);
    NSRect::new(
        NSPoint::new(
            rect.origin.x + (rect.size.width - fitted.width) / 2.0,
            rect.origin.y + (rect.size.height - fitted.height) / 2.0,
        ),
        fitted,
    )
}
